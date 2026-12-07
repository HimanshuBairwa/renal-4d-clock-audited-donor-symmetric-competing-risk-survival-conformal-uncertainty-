import numpy as np


def tv_median(profiles, weights):
    p, w = np.asarray(profiles, dtype=float), np.asarray(weights, dtype=float)
    if (p.ndim != 2 or not len(p) or w.shape != (len(p),) or not np.isfinite(p).all() or
            (p < 0).any() or not np.allclose(p.sum(axis=1), 1., rtol=0, atol=1e-10) or
            not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0):
        raise ValueError("weighted TV median requires simplex rows and nonnegative mass")
    d = p.shape[1]
    order = np.argsort(p, axis=0, kind="stable")
    endpoints = np.clip(np.take_along_axis(p, order, axis=0), 0., 1.)
    length = np.diff(np.vstack((np.zeros(d), endpoints, np.ones(d))), axis=0).ravel()
    cumulative_weight = np.vstack((np.zeros(d), np.cumsum(w[order], axis=0)))
    slope = (cumulative_weight - .5*w.sum()).ravel()
    rank = np.argsort(slope, kind="stable")
    steps = length[rank]
    start = np.r_[0., np.cumsum(steps[:-1])]
    fill = np.clip(1. - start, 0., steps)
    med = np.bincount(rank % d, weights=fill, minlength=d)
    return med / med.sum(), float(slope[rank[np.flatnonzero(fill)[-1]]])


def tv_subgradient(profiles, weights, q):
    p, w, x = np.asarray(profiles), np.asarray(weights)[:, None], np.asarray(q)
    return ((w*(p < x)).sum(axis=0) - w.sum()/2., (w*(p <= x)).sum(axis=0) - w.sum()/2.)


def sphere_log(source, destination):
    a, b = np.asarray(source), np.asarray(destination)
    cosine = np.clip(np.sum(a*b, axis=-1, keepdims=True), 0., 1.)
    perpendicular = b - cosine*a
    sine = np.linalg.norm(perpendicular, axis=-1, keepdims=True)
    angle = np.arctan2(sine, cosine)
    return perpendicular * np.divide(angle, sine, out=np.ones_like(angle), where=sine > 1e-14)


def sphere_exp(source, tangent):
    v = np.asarray(tangent)
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.cos(length)*source + np.sinc(length/np.pi)*v


def slerp(source, destination, fraction):
    t = np.asarray(fraction, dtype=float)
    return sphere_exp(source, t * sphere_log(source, destination))


def fr_action(source, destination, duration):
    t = np.asarray(duration, dtype=float)
    if (t <= 0).any() or not np.isfinite(t).all():
        raise ValueError("action requires a positive time interval")
    return 4 * np.square(sphere_log(source, destination)).sum(axis=-1) / t


def sqrt_tangent(composition, field):
    p, a = np.asarray(composition), np.asarray(field)
    return .5*np.sqrt(p)*(a - np.sum(p*a, axis=-1, keepdims=True))


def mirror_step(composition, field, duration):
    p = np.asarray(composition)
    if (p <= 0).any():
        raise ValueError("positive interior required for logit flow")
    y = np.log(p) + np.asarray(duration)*field
    y = np.exp(y - np.max(y, axis=-1, keepdims=True))
    return y / y.sum(axis=-1, keepdims=True)


def graph_action(composition, velocity, incidence, mobility):
    p, z, d, w = (np.asarray(a, dtype=float) for a in (composition, velocity, incidence, mobility))
    if (p.ndim != 1 or z.shape != p.shape or d.ndim != 2 or d.shape != (len(p), w.size) or
            w.ndim != 1 or np.any(p <= 0) or np.any(w <= 0) or not np.isclose(z.sum(), 0.) or
            not np.isclose(p.sum(), 1.) or not np.allclose(d.sum(axis=0), 0.)):
        raise ValueError("kinetics require an interior composition and zero-sum flux constraint")
    u = np.linalg.solve((d*w) @ d.T + np.diag(p), z)
    return float(z@u), w*(d.T@u), p*u, u
