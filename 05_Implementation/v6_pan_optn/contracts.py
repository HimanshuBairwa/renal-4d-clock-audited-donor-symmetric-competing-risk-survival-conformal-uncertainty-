import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def components(recipient, donor):
    r0, d0 = np.asarray(recipient), np.asarray(donor)
    if r0.ndim != 1 or r0.shape != d0.shape:
        raise ValueError('one patient and one donor key per input row required')
    def encode(a):
        if a.dtype.kind in 'iu':
            return pd.factorize(pd.Series(a).where(a > 0), sort=True)
        text = pd.Series(a, dtype='string').str.strip()
        return pd.factorize(text.mask(text.isin(['', '.', '0'])), sort=True)

    r, ru = encode(r0)
    d, du = encode(d0)
    both = (r >= 0) & (d >= 0)
    size = len(ru) + len(du)
    graph = coo_matrix((np.ones(both.sum(), dtype=np.int8), (r[both], d[both] + len(ru))),
                       shape=(size, size)).tocsr()
    _, vertex = connected_components(graph, directed=False)
    g = np.full(len(r), -1, dtype=np.int32)
    g[r >= 0] = vertex[r[r >= 0]]
    donor_only = (r < 0) & (d >= 0)
    g[donor_only] = vertex[d[donor_only] + len(ru)]
    return g


def assign_folds(group, strata, seed, n_folds):
    g, s = np.asarray(group), np.asarray(strata, dtype=np.int64)
    if g.ndim != 1 or g.shape != s.shape or (g < 0).any():
        raise ValueError('cannot assign unknown components or unaligned strata')
    groups, inv = np.unique(g, return_inverse=True)
    if n_folds < 3 or len(groups) < n_folds:
        raise ValueError('insufficient components for distinct proper, calibration and test')
    rep = np.full(len(groups), np.iinfo(np.int64).max)
    np.minimum.at(rep, inv, s)
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(groups)), rep))
    result = np.empty(len(groups), dtype=np.int8)
    result[order] = np.arange(len(groups)) % n_folds
    return result[inv]


def fold_split(folds, test, n_folds):
    f = np.asarray(folds)
    if ((f < 0) | (f >= n_folds)).any() or not 0 <= test < n_folds or n_folds < 3:
        raise ValueError('invalid fold assignment')
    cal = (test + 1) % n_folds
    return np.flatnonzero((f != cal) & (f != test)), np.flatnonzero(f == cal), np.flatnonzero(f == test)


def stratified_sample(strata, size, seed):
    strata = np.asarray(strata)
    if size is None or size >= len(strata):
        return np.arange(len(strata))
    if size < 1:
        raise ValueError('sample budget must be positive')
    _, inv, counts = np.unique(strata, return_inverse=True, return_counts=True)
    desired = counts * (size / len(strata))
    quota = desired.astype(int)
    extra = np.argsort(quota - desired, kind='stable')[:size - quota.sum()]
    quota[extra] += 1
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(inv)), inv))
    offsets = np.repeat(np.r_[0, np.cumsum(counts[:-1])], counts)
    return np.sort(order[np.arange(len(inv)) - offsets < quota[inv[order]]])


def number(s, lower, upper):
    x = pd.to_numeric(s, errors='coerce')
    return x.where(x.between(lower, upper)).to_numpy(dtype=np.float32, na_value=np.nan)


def kdpi(s):
    return number(s.where(s.str.fullmatch(r'\d+(?:\.\d+)?%'), '').str.rstrip('%'), 0, 100)


def dates(s, validation=False):
    fmt = '%d%b%Y:%H:%M:%S.%f' if validation else '%m/%d/%Y'
    parsed = pd.to_datetime(s, format=fmt, errors='coerce')
    return (parsed - pd.Timestamp('1970-01-01')).dt.days.to_numpy(dtype=np.float64, na_value=np.nan)


def availability(form, validated, measured):
    f, v, m = (np.asarray(x, float) for x in (form, validated, measured))
    return np.where(np.isfinite(f) & np.isfinite(v) & (v >= f), np.fmax(v, m), np.nan)


def available_prefix(form, validated, measured, cutoff):
    return availability(form, validated, measured) <= cutoff


def drug_state(flags):
    values = np.asarray(flags)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError('at least one formulation flag per visit required')
    return np.where((values == '1').any(axis=1), 1, np.where((values == '0').all(axis=1), 0, -1)).astype(np.int8)


def kidney_cause(days, status, death_with_function):
    t, s, d = np.asarray(days), np.asarray(status), np.asarray(death_with_function)
    a = np.select([(s == 0) & (d != 'Y'), (s == 1) & (d == 'N'), (s == 1) & (d == 'Y')],
                  [0, 1, 2], default=-1)
    return np.where(np.isfinite(t) & (t >= 0), a, -1).astype(np.int8)
