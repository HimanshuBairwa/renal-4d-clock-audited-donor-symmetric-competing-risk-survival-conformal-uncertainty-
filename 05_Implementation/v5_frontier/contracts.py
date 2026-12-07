from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class History:
    x: np.ndarray
    measured: np.ndarray
    available: np.ndarray
    landmark: float


def history(values, measured, available, landmark):
    x, m, a = (np.asarray(v, dtype=float) for v in (values, measured, available))
    if x.ndim != 2 or m.shape != a.shape or m.shape != (len(x),) or not np.isfinite(landmark):
        raise ValueError("invalid form dimensions or landmark")
    kept = np.flatnonzero(np.isfinite(m) & np.isfinite(a) & (m <= a) & (a <= landmark))
    order = kept[np.lexsort((kept, m[kept], a[kept]))]
    return History(x[order], m[order], a[order], float(landmark))


@dataclass(frozen=True)
class Scaler:
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, chunks):
        chunks = tuple(chunks)
        count = total = None
        for x in chunks:
            x = np.asarray(x, dtype=float)
            ok = np.isfinite(x)
            n = ok.sum(axis=0)
            s = np.where(ok, x, 0.).sum(axis=0)
            count = n if count is None else count + n
            total = s if total is None else total + s
        if count is None:
            raise ValueError("cannot fit scaler without proper rows")
        center = total / np.maximum(count, 1)
        squares = np.zeros_like(center)
        for x in chunks:
            x = np.asarray(x, dtype=float)
            squares += np.square(np.where(np.isfinite(x), x - center, 0.)).sum(axis=0)
        scale = np.sqrt(squares / np.maximum(count, 1))
        return cls(center, np.where(scale > 1e-12, scale, 1.))

    def transform(self, x, *, mask=True):
        x = np.asarray(x, dtype=float)
        present = np.isfinite(x)
        z = np.where(present, (x - self.center) / self.scale, 0.)
        return np.concatenate((z, present), axis=-1) if mask else z


def pack(histories, scaler):
    n, width = len(histories), max(1, max(len(row.x) for row in histories))
    x = np.zeros((n, width, 2 * len(scaler.center)), dtype=np.float64)
    gaps = np.zeros((n, width), dtype=np.float64)
    mask = np.zeros((n, width), dtype=bool)
    age = np.zeros(n, dtype=np.float64)
    for i, row in enumerate(histories):
        k = len(row.x)
        if k:
            x[i, :k] = scaler.transform(row.x)
            mask[i, :k] = True
            gaps[i, 1:k] = np.diff(row.available)
            age[i] = row.landmark - row.available[-1]
    return x, gaps, mask, age


def assert_disjoint(groups, *parts):
    g = np.asarray(groups)
    seen = set()
    for part in parts:
        here = set(g[np.asarray(part, dtype=int)])
        if here & seen:
            raise ValueError("recipient appears in more than one partition")
        seen |= here


def proper_calibration(groups, development, seed, fraction):
    g, ix = np.asarray(groups), np.asarray(development, dtype=int)
    groups_in_dev = np.unique(g[ix])
    if len(groups_in_dev) < 2 or not 0 < fraction < 1:
        raise ValueError("a proper/calibration split needs two or more recipients")
    n = min(len(groups_in_dev) - 1, max(1, int(len(groups_in_dev) * fraction)))
    calids = np.random.default_rng(seed).permutation(groups_in_dev)[:n]
    take = np.isin(g[ix], calids)
    proper, cal = ix[~take], ix[take]
    assert_disjoint(g, proper, cal)
    return proper, cal
