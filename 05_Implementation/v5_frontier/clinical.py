import numpy as np


def hazard_inputs(rates, knots):
    a, k = np.asarray(rates, dtype=float), np.asarray(knots, dtype=float)
    if (a.ndim != 3 or k.ndim != 1 or k.size != a.shape[1] + 1 or k.size < 2 or
            k[0] != 0 or not np.isfinite(k).all() or np.any(np.diff(k) <= 0) or
            not np.isfinite(a).all() or np.any(a < 0) or a.shape[2] < 1):
        raise ValueError("invalid rates or hazard knot grid")
    return a, k


def exposure(times, knots):
    return np.clip(np.asarray(times)[..., None] - knots[:-1], 0., np.diff(knots))


def curves(rates, knots, times):
    a, k = hazard_inputs(rates, knots)
    t = np.atleast_1d(np.asarray(times, dtype=float))
    if t.ndim != 1 or not np.isfinite(t).all() or (t < 0).any() or (t > k[-1]).any():
        raise ValueError("curve query outside fitted horizon")
    total = a.sum(axis=2)
    kexp = total * np.diff(k)
    start = np.exp(-np.c_[np.zeros(len(a)), np.cumsum(kexp, axis=1)[:, :-1]])
    share = np.divide(a, total[..., None], out=np.zeros_like(a), where=total[..., None] > 0)
    h = total[:, None, :] * exposure(t, k)[None, :, :]
    incidence = np.einsum("ntb,nbc->ntc", start[:, None, :] * (-np.expm1(-h)), share)
    return np.exp(-h.sum(axis=2)), incidence


def hazard_nll(rates, knots, time, cause):
    a, k = hazard_inputs(rates, knots)
    t, d = np.asarray(time, dtype=float), np.asarray(cause)
    if (t.shape != (len(a),) or d.shape != t.shape or d.dtype.kind not in "iu" or
            not np.isfinite(t).all() or (t < 0).any() or (t > k[-1]).any() or
            (d < 0).any() or (d > a.shape[2]).any()):
        raise ValueError("invalid survival observation")
    e = exposure(t, k)
    loss = np.einsum("nbc,nb->n", a, e)
    grad = np.broadcast_to(e[..., None], a.shape).copy()
    event = np.flatnonzero(d > 0)
    b = np.minimum(np.searchsorted(k, t[event], side="right") - 1, a.shape[1] - 1)
    ix = (event, b, d[event] - 1)
    selected = a[ix]
    if (selected <= 0).any():
        raise ValueError("observed event has zero hazard")
    loss[event] -= np.log(selected)
    grad[ix] -= 1. / selected
    return loss, grad


def _spline_inputs(levels, probabilities, tail_scale, value):
    q, p, s, y = (np.asarray(a, dtype=float) for a in (levels, probabilities, tail_scale, value))
    if (q.ndim != 2 or p.ndim != 1 or p.size < 2 or q.shape[1] != p.size or
            s.shape != (len(q),) or y.shape != s.shape or p[0] != 0 or p[-1] >= 1 or
            not np.isfinite(q).all() or not np.isfinite(p).all() or not np.isfinite(s).all() or
            np.isnan(y).any() or np.any(q[:, 0] != 0) or np.any(np.diff(q, axis=1) <= 0) or
            np.any(s <= 0) or np.any(np.diff(p) <= 0)):
        raise ValueError("invalid monotone quantile spline")
    return q, p, s, y


def spline_cdf(levels, probabilities, tail_scale, value):
    q, p, s, y = _spline_inputs(levels, probabilities, tail_scale, value)
    fraction = np.clip((y[:, None] - q[:, :-1]) / np.diff(q, axis=1), 0., 1.)
    rem = np.maximum(y - q[:, -1], 0.)
    return fraction @ np.diff(p) - (1 - p[-1]) * np.expm1(-rem / s)


def spline_ppf(levels, probabilities, tail_scale, value):
    q, p, s, u = _spline_inputs(levels, probabilities, tail_scale, value)
    if (u < 0).any() or (u > 1).any():
        raise ValueError("quantile probability outside [0, 1]")
    fraction = np.clip((u[:, None] - p[:-1]) / np.diff(p), 0., 1.)
    out = np.einsum("nm,nm->n", np.diff(q, axis=1), fraction)
    tail = (u > p[-1]) & (u < 1)
    out[tail] += s[tail] * (np.log1p(-p[-1]) - np.log1p(-u[tail]))
    out[u == 1] = np.inf
    return out


def spline_crps(levels, probabilities, tail_scale, value):
    q, p, s, y = _spline_inputs(levels, probabilities, tail_scale, value)
    if not np.isfinite(y).all():
        raise ValueError("CRPS requires finite observations")
    w, dp = np.diff(q, axis=1), np.diff(p)
    u = np.clip((y[:, None] - q[:, :-1]) / w, 0., 1.)
    a, z = p[:-1], p[:-1] + dp * u
    lower = w * u * (a*a + a*z + z*z) / 3.
    b, c = 1 - z, 1 - p[1:]
    upper = w * (1-u) * (b*b + b*c + c*c) / 3.
    d, r = np.maximum(y - q[:, -1], 0.), 1-p[-1]
    h = d / s
    expm = np.expm1(-h)
    loss = (lower + upper).sum(axis=1) + d + 2*r*s*expm + .5*r*r*s + np.maximum(-y, 0.)
    g = np.zeros_like(q)
    g[:, :-1] += 2*dp*(.5*(1-u)**2 - a/2. - dp/6.)
    g[:, 1:] += 2*dp*(.5*(1-u*u) - a/2. - dp/3.)
    g[:, -1] += 2*r*expm + r*r
    return loss, g, 2*r*(expm + h*np.exp(-h)) + .5*r*r


def pinball(levels, probabilities, value):
    z = np.asarray(value)[:, None] - levels[:, 1:]
    p = np.asarray(probabilities)[1:]
    return np.maximum(p*z, (p-1)*z).mean(axis=1)
