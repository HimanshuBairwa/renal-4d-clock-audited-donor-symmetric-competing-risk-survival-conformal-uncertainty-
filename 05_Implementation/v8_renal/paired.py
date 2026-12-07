import numpy as np


def deferred_brier(pred, reference, y):
    """Rowwise candidate-minus-reference Brier contrast in factored form."""
    p, b, y = (np.asarray(v, float) for v in (pred, reference, y))
    if p.shape != b.shape or p.shape != y.shape:
        raise ValueError('Brier contrasts require identical rows')
    return (b - p) * (2*y - p - b)


class _WeightedRank:
    def __init__(self, pred, y, w, group):
        j = np.argsort(pred, kind='stable')
        self.pos = w[j] * (y[j] == 1)
        self.neg = w[j] * (y[j] == 0)
        self.group = group[j]
        self.starts = np.flatnonzero(np.r_[True, pred[j][1:] != pred[j][:-1]]) if len(j) else np.empty(0, int)

    def auc(self, multiplicity):
        if not len(self.group):
            return np.nan
        m = multiplicity[self.group]
        pos = np.add.reduceat(self.pos * m, self.starts)
        neg = np.add.reduceat(self.neg * m, self.starts)
        norm = pos.sum() * neg.sum()
        return float(pos @ (np.cumsum(neg) - .5*neg) / norm) if norm > 0. else np.nan


def sorted_auc_runs(y, pred, weight):
    """Per-score positive and negative IPCW sums in ascending score order."""
    y, p, w = map(np.asarray, (y, pred, weight))
    if (y.ndim != 1 or y.shape != p.shape or y.shape != w.shape or not np.isin(y, [-1, 0, 1]).all()
            or not np.all(np.isfinite(w) & (w >= 0.)) or np.any((y < 0) & (w != 0))):
        raise ValueError('invalid weighted ranking rows')
    take = w > 0.
    p, y, w = p[take], y[take], w[take]
    if not len(p):
        return np.empty((0, 3), float)
    if not np.isfinite(p).all():
        raise ValueError('rank scores must be finite for known outcomes')
    order = np.argsort(p, kind='stable')
    p, y, w = p[order], y[order], w[order]
    start = np.flatnonzero(np.r_[True, p[1:] != p[:-1]])
    return np.column_stack((p[start], np.add.reduceat(w*(y == 1), start), np.add.reduceat(w*(y == 0), start)))


def merge_auc_runs(runs):
    """Tie-aware exact weighted concordance across arbitrary fold boundaries."""
    from heapq import merge
    from itertools import groupby
    from math import fsum

    runs = list(runs)
    total_pos = fsum(fsum(a[:, 1]) for a in runs)
    total_neg = fsum(fsum(a[:, 2]) for a in runs)
    if not total_pos or not total_neg:
        return None
    neg_before = 0.

    def credits():
        nonlocal neg_before
        for _, same_score in groupby(merge(*runs, key=lambda v: v[0]), key=lambda v: v[0]):
            ties = list(same_score)
            pos = fsum(v[1] for v in ties)
            neg = fsum(v[2] for v in ties)
            yield pos*(neg_before+.5*neg)
            neg_before += neg

    return fsum(credits()) / (total_pos * total_neg)


def _ci(values):
    finite = values[np.isfinite(values)]
    return np.quantile(finite, [.025, .975]).tolist() if len(finite) > 1 else None


def paired_component_delta(pred, reference, y, weights, groups, *, n_boot=3999, seed):
    """Fixed-fit component bootstrap for HT Brier and IPCW-weighted pair AUROC."""
    p, b, y, w = (np.asarray(v, float) for v in (pred, reference, y, weights))
    g = np.asarray(groups)
    if (p.ndim != 1 or not len(p) or not all(v.shape == p.shape for v in (b, y, w, g)) or n_boot < 2
            or not np.all(np.isfinite(w) & (w >= 0)) or np.any((y < 0) & (w != 0))
            or not np.isin(y, [-1, 0, 1]).all() or not all(np.all((0 <= v) & (v <= 1)) for v in (p, b))):
        raise ValueError('paired inference requires aligned risks, known weights and component tickets')
    _, group, size = np.unique(g, return_inverse=True, return_counts=True)
    known = w > 0
    delta = np.bincount(group, weights=w * deferred_brier(p, b, y))
    ranks = [_WeightedRank(v[known], y[known], w[known], group[known]) for v in (p, b)]
    n = len(size)
    candidate, baseline = (r.auc(np.ones(n)) for r in ranks)
    rng = np.random.default_rng(seed)
    br = np.empty(n_boot)
    au = np.empty(n_boot)
    for j in range(n_boot):
        m = np.bincount(rng.integers(n, size=n), minlength=n)
        br[j] = (m @ delta) / float(m @ size) if known.any() else np.nan
        au[j] = ranks[0].auc(m) - ranks[1].auc(m)
    return {'brier_delta': float(delta.sum()/len(y)) if known.any() else None, 'brier_ci95': _ci(br),
            'auc_delta': float(candidate-baseline) if np.isfinite(candidate-baseline) else None, 'auc_ci95': _ci(au),
            'components': n, 'rows': len(y), 'auc_valid_draws': int(np.isfinite(au).sum()), 'draws': n_boot,
            'scope': 'paired fixed-fit component bootstrap; censoring weights and held-out predictions are fixed'}
