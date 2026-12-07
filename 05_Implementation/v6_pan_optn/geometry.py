import numpy as np


def power_path(origin, anchor, fraction, power):
    p, q = np.asarray(origin, float), np.asarray(anchor, float)
    f = np.asarray(fraction, float)[..., None]
    if not 0 < power <= 1 or (p < 0).any() or (q < 0).any() or ((f < 0) | (f > 1)).any():
        raise ValueError('invalid simplex path input')
    raw = ((1-f)*p**power + f*q**power)**(1/power)
    total = raw.sum(-1, keepdims=True)
    if (total <= 0).any() or not np.isfinite(total).all():
        raise ValueError('path endpoints must have positive finite mass')
    return raw / total


def tv_anchor(profiles, weights):
    p, w = np.asarray(profiles, float), np.asarray(weights, float)
    if (p.ndim != 2 or w.shape != (len(p),) or not len(p) or not np.isfinite(w).all()
            or (w < 0).any() or not w.sum() > 0 or (p < 0).any() or not np.allclose(p.sum(1), 1.)):
        raise ValueError('expected weighted, closed simplex rows')
    order = np.argsort(p, axis=0, kind='stable')
    ordered = np.take_along_axis(p, order, axis=0)
    gaps = np.diff(ordered, axis=0, prepend=0., append=1.)
    slopes = np.r_[np.full((1, p.shape[1]), -w.sum()), 2*np.cumsum(w[order], axis=0)-w.sum()]
    priority = np.argsort(slopes.ravel(), kind='stable')
    volume = gaps.ravel()[priority]
    used = np.minimum(volume, np.maximum(0., 1.-np.r_[0., np.cumsum(volume[:-1])]))
    return np.bincount(priority % p.shape[1], weights=used, minlength=p.shape[1])
