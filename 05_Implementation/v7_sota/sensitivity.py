import numpy as np


def _positivity(e, gamma):
    e = np.asarray(e, float)
    if not np.all((e > 0) & (e < 1)) or not np.isfinite(gamma) or gamma < 1:
        raise ValueError('sensitivity analysis requires strict positivity and finite Gamma >= 1')
    return e


def sharp_arm(y, e, gamma):
    _positivity(e, gamma)
    z = np.sort(np.asarray(y, float))
    if z.ndim != 1 or not len(z) or not np.isfinite(z).all() or np.ndim(e):
        raise ValueError('sharp empirical arm requires a single propensity and finite outcomes')
    q = 1 / (1 + gamma)
    tail = np.clip(q * len(z) - np.arange(len(z)), 0, 1)
    lo, hi = e + (1-e)/gamma, e + (1-e)*gamma
    return lo*z.mean() + (hi-lo)*np.array([tail@z, tail@z[::-1]])/len(z)


def manski_use(recovered, outcome):
    a, y = np.asarray(recovered), np.asarray(outcome, float)
    if a.ndim != 1 or not len(a) or y.shape != a.shape or not np.isin(a, [0, 1]).all():
        raise ValueError('Manski bounds require aligned binary recovery and use')
    known = (a == 1) & np.isfinite(y)
    if not np.isin(y[known], [0, 1]).all() or np.isfinite(y[a == 0]).any():
        raise ValueError('hypothetical use is not observed in the non-recovered arm')
    lower = float(np.mean(known & (y == 1)))
    return [lower, lower + float(np.mean(~known))]


def binary_dvds(payoff, arm, propensity, mean, gamma):
    y, a, e, m = (np.asarray(x) for x in (payoff, arm, propensity, mean))
    _positivity(e, gamma)
    if (y.ndim != 1 or y.shape != a.shape or y.shape != e.shape or m.shape != (len(y), 2)
            or not np.isin(a, [0, 1]).all() or not np.all((0 <= m) & (m <= 1)) or not np.isfinite(y).all()):
        raise ValueError('DVDS needs a resolved or augmented payoff and two fitted binary means')
    q = 1 / (1 + gamma)
    out = []
    for j, ea in enumerate((1-e, e)):
        scores = []
        ia = a == j
        for sign, t in ((-1, m[:, j] > 1-q), (1, m[:, j] > q)):
            transform = lambda z: z/gamma + (1-1/gamma)*(t + sign*np.maximum(sign*(z-t), 0)/q)
            w0, w1 = transform(0.), transform(1.)
            fit = w0 + (w1-w0)*m[:, j]
            observed = w0 + (w1-w0)*y
            scores.append(np.where(ia, y + (1-ea)/ea*(observed-fit), fit))
        out.append(np.column_stack(scores))
    return np.stack(out, axis=1)


def hajek_extrema(contrast, arm_probability, gamma, mass):
    p = _positivity(arm_probability, gamma)
    z, m = np.asarray(contrast, float), np.asarray(mass, float)
    if (z.shape != p.shape or z.shape != m.shape or z.ndim != 1 or not len(z)
            or not np.isfinite(z).all() or not np.isfinite(m).all() or not (m > 0).all()):
        raise ValueError('policy comparison needs supported observations and positive capture mass')
    order = np.argsort(z, kind='stable')
    z, p, m = z[order], p[order], m[order]
    lo, hi = m*(1+(1-p)/p/gamma), m*(1+(1-p)/p*gamma)
    bonus = hi-lo
    mass_prefix, value_prefix = np.r_[0., np.cumsum(bonus)], np.r_[0., np.cumsum(bonus*z)]
    d, v = lo.sum(), lo@z
    lower = np.min((v + value_prefix)/(d + mass_prefix))
    upper = np.max((v + value_prefix[-1] - value_prefix)/(d + mass_prefix[-1] - mass_prefix))
    return np.array([lower, upper])


def nephron_falsification(feature,residual,weights,groups,era,*,min_components,n_boot,seed):
    x,y,w,g,e = map(np.asarray,(feature,residual,weights,groups,era))
    if x.ndim!=1 or not all(v.shape==x.shape for v in (y,w,g,e)) or n_boot<2 or min_components<2:
        raise ValueError('falsification requires aligned development-only components and two eras')
    rng = np.random.default_rng(seed)
    eras = {}
    def coefficient(a,b):
        a,b = a-a.mean(),b-b.mean()
        ss = a@a
        return float(a@b/ss) if ss>0. else np.nan
    for j in (0,1):
        use = np.isfinite(x)&np.isfinite(y)&np.isfinite(w)&(w>0.)&(e==j)
        _, index = np.unique(g[use],return_inverse=True)
        mass = np.bincount(index,weights=w[use])
        if len(mass)<min_components:
            continue
        a,b = (np.bincount(index,weights=w[use]*z[use])/mass for z in (x,y))
        obs = coefficient(a,b)
        if not np.isfinite(obs):
            continue
        shuffled = rng.permutation(a)
        draws = [[],[]]
        for start in range(0,n_boot,64):
            indices = rng.integers(len(a),size=(min(64,n_boot-start),len(a)))
            b0 = b[indices]; b0 -= b0.mean(1,keepdims=True)
            for z,buffer in zip((a,shuffled),draws):
                z0 = z[indices]; z0 -= z0.mean(1,keepdims=True)
                denom = np.square(z0).sum(1)
                buffer.extend((z0*b0).sum(1)[denom>0.]/denom[denom>0.])
        ci = [np.quantile(res,[.025,.975]).tolist() if len(res)>1 else None for res in draws]
        eras[str(j)] = {'coefficient':obs,'ci95':ci[0],'shuffled_coefficient':coefficient(shuffled,b),'shuffled_ci95':ci[1],
                        'shuffle_null_not_excluded':None if ci[1] is None else ci[1][0]<=0.<=ci[1][1]}
    return {'status':'measured' if len(eras)==2 else 'blocked','eras':eras,
            'same_direction_by_era':None if len(eras)!=2 else eras['0']['coefficient']*eras['1']['coefficient']>0.,
            'scope':'development residual association and donor-component shuffle within era; not a mechanism or selection gate'}
