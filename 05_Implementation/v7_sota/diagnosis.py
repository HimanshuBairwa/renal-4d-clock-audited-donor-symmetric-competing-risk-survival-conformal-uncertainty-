from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial.distance import cdist
from scipy.special import digamma, expit, logit, polygamma, softmax, xlogy
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from v5_frontier.diagnostic_pilot import KernelFit, _logistic, group_folds, transform_assay
from v6_pan_optn.public import _diagnostic_predict, diagnostic_weights


BASES = ('c5_logistic', 'stability_screened_elasticnet', 'variance_shrunk_logistic', 'clr_logistic')
PROB_FLOOR = 1e-8


def _group_weights(g):
    _, inverse, counts = np.unique(g,return_inverse=True,return_counts=True)
    w = 1/counts[inverse]
    return w/w.mean()


def _default_assay(counts):
    return 'positive_panel' if counts else 'native_array'


def _assay_transform(x, assay_scale, eps=1e-3):
    a = np.asarray(x, float)
    if a.ndim != 2 or not a.shape[1] or not np.isfinite(a).all():
        raise ValueError('assay matrix must be finite and two-dimensional')
    if assay_scale == 'native_array':
        return a.copy()
    if assay_scale not in ('positive_panel', 'fpkm'):
        raise ValueError('unregistered assay scale')
    if (a < 0).any() or (a.sum(1) <= 0).any():
        raise ValueError('relative assay requires nonnegative rows with positive total')
    comp = (1 - eps) * a / a.sum(1, keepdims=True) + eps / a.shape[1]
    z = np.log(comp)
    return z - z.mean(1, keepdims=True)


def _recipient_q(g):
    _, inv, counts = np.unique(g, return_inverse=True, return_counts=True)
    q = 1. / counts[inv]
    return q, len(counts)


def _fit_scaling(a, q, rho):
    w = q / q.sum()
    mu = w @ a
    var = w @ np.square(a - mu)
    spread = max(1e-8, float(np.median(var[var > 0]))) if (var > 0).any() else 1.
    return mu, np.sqrt((1 - rho) * var + rho * spread)


def _apply_scaling(a, mu, den):
    return np.clip((a - mu) / den, -6., 6.)


def _prior(y, q):
    n_people = q.sum()
    return (q @ y + .5) / (n_people + 1.)


def _weighted_logit(z, y, q, c):
    """Weighted L2 logistic regression with the exact closed-form gradient (drop-in for sklearn lbfgs).

    Minimizes sum_i q_i log(1+exp(-s_i y_i)) + w . s_i^2 / 2 over scores s = z @ beta, matching
    sklearn's LogisticRegression(lbfgs) L2 objective; sample weights q_i are normalized by their mean
    exactly as sklearn does. Converged solution is unique, so policy losses/choices match the earlier
    lbfgs runs to numerical precision.
    """
    z = np.asarray(z, float)
    y_s = np.where(np.asarray(y) > 0, 1., -1.)
    w = np.asarray(q, float)
    design = np.column_stack((np.ones(len(z)), z))
    reg = np.r_[0., np.full(z.shape[1], 1. / float(c))]

    def f(b):
        m = y_s * (design @ b)
        loss = w @ np.logaddexp(0., -m) + .5 * (reg @ np.square(b))
        grad = -design.T @ (w * y_s / (1. + np.exp(m))) + reg * b
        return loss, grad

    out = minimize(f, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B',
                   options={'ftol': 1e-11, 'gtol': 1e-8, 'maxiter': 400})
    if not out.success:
        raise ArithmeticError('weighted logistic did not converge: ' + str(out.message))
    return out.x


def _logit_proba(z, beta):
    z = np.asarray(z, float)
    return 1. / (1. + np.exp(-(beta[0] + z @ beta[1:])))


def _prepare_bases(x, g, ev, prior, assay_scale, rho, zero_mass):
    """One assay transform + scaling shared by every base in a refit (reused arithmetic, same values)."""
    q, n_people = _recipient_q(g)
    a = _assay_transform(x, assay_scale, zero_mass)
    b = _assay_transform(ev, assay_scale, zero_mass)
    mu, den = _fit_scaling(a, q, rho)
    z, qb = _apply_scaling(a, mu, den), _apply_scaling(b, mu, den)
    d = _sqdist(z, z)
    return {'q': q, 'n_people': n_people, 'a': a, 'b': b, 'z': z, 'qb': qb, 'prior': prior,
            'band': _cross_bandwidth(z, q, g, d), 'd2': d, 'q_sq': np.einsum('ij,ij->i', qb, qb)}


def _rbf_from_prep(prep, y, kernel_logistic_c, fallback):
    z, qb, q = prep['z'], prep['qb'], prep['q']
    band = prep['band']
    gram = np.exp(-prep['d2'] / band)
    eig, vec = np.linalg.eigh((gram + gram.T) / 2)
    keep = eig > max(1e-12, 1e-12 * float(eig[-1]))
    if not keep.any():
        return fallback
    dual = vec[:, keep] / np.sqrt(eig[keep])
    beta = _weighted_logit(gram @ dual, y, q, float(kernel_logistic_c))
    cross = _logit_proba(np.exp(-_sqdist(qb, z, prep['q_sq']) / band) @ dual, beta)
    return np.clip(cross, PROB_FLOOR, 1 - PROB_FLOOR)


def _sqdist(a, b, a_sq=None, b_sq=None):
    """Squared Euclidean distances by one BLAS GEMM (same definition as cdist 'sqeuclidean')."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    sa = np.einsum('ij,ij->i', a, a) if a_sq is None else a_sq
    sb = np.einsum('ij,ij->i', b, b) if b_sq is None else b_sq
    return np.maximum(sa[:, None] + sb[None, :] - 2. * (a @ b.T), 0.)


def _moderated_from_prep(prep, y, features, moderated_c, fallback):
    from scipy.optimize import brentq
    from scipy.special import digamma, polygamma
    z, qb, q, n_people = prep['z'], prep['qb'], prep['q'], prep['n_people']
    class_mean = []
    for c in (0, 1):
        use = y == c
        if not use.any():
            return fallback
        class_mean.append(z[use].T @ q[use] / q[use].sum())
    m0, m1 = class_mean
    nu = max(1., n_people - 2.)
    resid = z - np.where(y[:, None] == 1., m1, m0)
    v = np.maximum((q[:, None] * np.square(resid)).sum(0) / nu, 0.)
    positive = v[v > 0]
    floor = max(1e-12, 1e-6 * float(np.median(positive))) if len(positive) else 1e-12
    lv = np.log(np.maximum(v, floor)) - digamma(nu / 2) + np.log(nu / 2)
    excess = float(lv.var() - polygamma(1, nu / 2))
    low, high = polygamma(1, .01 / 2), polygamma(1, 200. / 2)
    if excess <= high:
        nu0 = 200.
    elif excess >= low:
        nu0 = .01
    else:
        nu0 = brentq(lambda f: polygamma(1, f / 2) - excess, .01, 200.)
    v0 = np.exp(lv.mean() + digamma(nu0 / 2) - np.log(nu0 / 2))
    moderated = (nu * v + nu0 * v0) / (nu + nu0)
    stat = np.abs(m1 - m0) / np.sqrt(np.maximum(moderated, 1e-12))
    keep = np.argsort(-stat, kind='stable')[:min(int(features), z.shape[1])]
    width = np.sqrt(len(keep))
    beta = _weighted_logit(z[:, keep] / width, y, q, float(moderated_c))
    return np.clip(_logit_proba(qb[:, keep] / width, beta), PROB_FLOOR, 1 - PROB_FLOOR)


def _moderated_ridge(x, y, g, ev, prior, assay_scale, *, features=36, moderated_c=2.0, rho=.5,
                     zero_mass=1e-3, fallback=None):
    from scipy.optimize import brentq
    from scipy.special import digamma, polygamma
    q, n_people = _recipient_q(g)
    a, b = _assay_transform(x, assay_scale, zero_mass), _assay_transform(ev, assay_scale, zero_mass)
    mu, den = _fit_scaling(a, q, rho)
    z, qb = _apply_scaling(a, mu, den), _apply_scaling(b, mu, den)
    class_mean = []
    for c in (0, 1):
        use = y == c
        if not use.any():
            return fallback
        class_mean.append(z[use].T @ q[use] / q[use].sum())
    m0, m1 = class_mean
    nu = max(1., n_people - 2.)
    resid = z - np.where(y[:, None] == 1., m1, m0)
    v = np.maximum((q[:, None] * np.square(resid)).sum(0) / nu, 0.)
    positive = v[v > 0]
    floor = max(1e-12, 1e-6 * float(np.median(positive))) if len(positive) else 1e-12
    lv = np.log(np.maximum(v, floor)) - digamma(nu / 2) + np.log(nu / 2)
    excess = float(lv.var() - polygamma(1, nu / 2))
    low, high = polygamma(1, .01 / 2), polygamma(1, 200. / 2)
    if excess <= high:
        nu0 = 200.
    elif excess >= low:
        nu0 = .01
    else:
        nu0 = brentq(lambda f: polygamma(1, f / 2) - excess, .01, 200.)
    v0 = np.exp(lv.mean() + digamma(nu0 / 2) - np.log(nu0 / 2))
    moderated = (nu * v + nu0 * v0) / (nu + nu0)
    stat = np.abs(m1 - m0) / np.sqrt(np.maximum(moderated, 1e-12))
    keep = np.argsort(-stat, kind='stable')[:min(int(features), z.shape[1])]
    width = np.sqrt(len(keep))
    beta = _weighted_logit(z[:, keep] / width, y, q, float(moderated_c))
    return np.clip(_logit_proba(qb[:, keep] / width, beta), PROB_FLOOR, 1 - PROB_FLOOR)


def _cross_bandwidth(z, q, g, d=None):
    d = _sqdist(z, z) if d is None else d
    gi, gj = np.triu_indices(len(z), 1)
    keep = (d[gi, gj] > 0) & (g[gi] != g[gj])
    if not keep.any():
        return 1.
    mass = (q[gi[keep]] * q[gj[keep]])
    vals = d[gi[keep], gj[keep]]
    order = np.argsort(vals, kind='stable')
    return float(vals[order[np.searchsorted(np.cumsum(mass[order]), mass.sum() * .5)]])


def _norm_rbf(x, y, g, ev, prior, assay_scale, *, kernel_logistic_c=5.0, rho=.5, zero_mass=1e-3, fallback=None):
    prep = _prepare_bases(x, g, ev, prior, assay_scale, rho, zero_mass)
    return _rbf_from_prep(prep, y, kernel_logistic_c, fallback)


def _lean_bases(x, y, g, ev, assay_scale, seed, opts):
    q, _ = _recipient_q(g)
    prep = _prepare_bases(x, g, ev, _prior(y, q), assay_scale, opts['variance_pooling'],
                          opts.get('relative_zero_mass', 1e-3))
    z, qb = prep['z'], prep['qb']
    width = np.sqrt(z.shape[1])
    beta = _weighted_logit(z / width, y, q, opts['log_shrinkage_c'])
    base = np.clip(_logit_proba(qb / width, beta), PROB_FLOOR, 1 - PROB_FLOOR)
    mod = _moderated_from_prep(prep, y, opts['features'], opts['moderated_c'], base)
    rbf = _rbf_from_prep(prep, y, opts['kernel_logistic_c'], base)
    return np.column_stack((base, mod, rbf))


def _lean_oof(x, y, g, parts, assay_scale, seed, opts):
    p = np.empty((len(y), 3))
    prior = np.empty(len(y))
    seen = np.zeros(len(y), int)
    for j, (a, b) in enumerate(parts):
        if np.intersect1d(g[a], g[b]).size:
            raise ValueError('diagnosis base fit crossed a recipient boundary')
        p[b] = _lean_bases(x[a], y[a], g[a], x[b], assay_scale, seed + j, opts)
        prior[b] = _prior(y[a], _recipient_q(g[a])[0])
        seen[b] += 1
    if (seen != 1).any():
        raise AssertionError('each row needs one genuinely out-of-recipient prediction')
    return p, prior


LEAN_NAMES = ('lean_variance_shrink', 'lean_moderated', 'lean_rbf')
BALANCE_REQUIRED = ('pairs', 'min_positive_fraction', 'balance_C', 'relative_pseudomass')


def fit_balance_base(x, y, g, *, spec):
    """Positive-weight opposite-tail log-ratio base fitted on one proper fit role only.

    Ratios are scale-invariant by construction: row scaling of the raw assay cancels inside the
    CLR transform, so u(kx)=u(x) exactly. A degenerate fit role (all-zero/non-finite/negative
    row, or fewer than 2*pairs valid opposite-sign features) is recorded as
    insufficient_balance_support and routed to the explicit identity-lean3 fallback.
    """
    missing = set(BALANCE_REQUIRED)-set(spec)
    if missing:
        raise ValueError('balance spec is incomplete: '+','.join(sorted(missing)))
    x, y, g = np.asarray(x, float), np.asarray(y), np.asarray(g)
    if x.ndim != 2 or len(y) != len(x) or g.shape != y.shape:
        raise ValueError('balance fit requires aligned rows and recipient tickets')
    if not np.isin(y, [0, 1]).all() or np.unique(y).size < 2:
        raise ValueError('balance fit needs both classes inside the proper role')
    pairs, floor = int(spec['pairs']), float(spec['min_positive_fraction'])
    if pairs < 1 or not 0. <= floor <= 1.:
        raise ValueError('invalid balance pairs or positive-fraction floor')
    q, n_people = _recipient_q(g)
    raw = np.asarray(x, float)
    fallback = {'selection_status': 'measured', 'admission': 'insufficient_balance_support',
                'fallback_reason': ''}
    if not np.isfinite(raw).all():
        return dict(fallback, fallback_reason='nonfinite_row')
    if (raw < 0).any() or (raw.sum(1) <= 0).any():
        return dict(fallback, fallback_reason='zero_row')
    pooling = float(spec.get('variance_pooling', .5))
    zero_mass = float(spec.get('relative_pseudomass', 1e-3))
    prep = _prepare_bases(x, g, x, _prior(y, q), 'positive_panel', pooling, zero_mass)
    z = prep['z']
    class_mean = np.array([np.average(z[y == c], axis=0, weights=q[y == c]) for c in (0, 1)])
    effect = class_mean[1]-class_mean[0]
    valid = (raw > 0).mean(0) >= floor
    order = np.argsort(effect, kind='stable')
    order = order[valid[order]]
    lo, hi = order[:pairs], order[-pairs:][::-1]
    if (len(lo) < pairs or len(hi) < pairs or np.unique(np.r_[lo, hi]).size != 2*pairs
            or not (effect[lo] < 0).all() or not (effect[hi] > 0).all()):
        return dict(fallback, fallback_reason='opposite_sign_support')
    balance = prep['a'][:, hi]-prep['a'][:, lo]
    mu, den = _fit_scaling(balance, q, pooling)
    width = np.sqrt(pairs)
    beta = _weighted_logit(_apply_scaling(balance, mu, den)/width, y, q, float(spec['balance_C']))
    return {'selection_status': 'measured', 'admission': 'admitted', 'fallback_reason': '',
            'lo': lo, 'hi': hi, 'class_mean': class_mean, 'effect': effect, 'scaler': np.r_[mu, den],
            'beta': beta, 'pairs': pairs, 'min_positive_fraction': floor,
            'balance_C': float(spec['balance_C']),
            'variance_pooling': pooling, 'zero_mass': zero_mass,
            'proper_people': int(n_people),
            'proper_rows': int(len(x)), 'proper_tickets': np.unique(g).copy()}


def predict_balance(model, eval_x, eval_tickets):
    """Score a fitted balance base; eval recipient tickets must be disjoint from the fit role.

    The per-row assay transform already enforces the single-specimen contract (finite,
    nonnegative, positive row total); there is deliberately no batch-level positivity floor,
    because one scored specimen must never depend on which other rows share its call.
    """
    if model.get('admission') != 'admitted':
        raise ValueError('balance candidate was not admitted; use the explicit identity fallback')
    g = np.asarray(eval_tickets)
    raw = np.asarray(eval_x, float)
    if raw.ndim != 2 or raw.shape[1] != model['class_mean'].shape[1] or g.shape != (len(raw),):
        raise ValueError('balance scoring requires aligned evaluation rows and recipient tickets')
    if np.intersect1d(np.asarray(model.get('proper_tickets', [])), g).size:
        raise ValueError('balance fit crossed a recipient boundary')
    m = int(model['pairs'])
    mu, den = model['scaler'][:m], model['scaler'][m:]
    width = np.sqrt(m)
    a = _assay_transform(raw, 'positive_panel', model.get('zero_mass', 1e-3))
    balance = a[:, model['hi']]-a[:, model['lo']]
    return np.clip(_logit_proba(_apply_scaling(balance, mu, den)/width, model['beta']),
                   PROB_FLOOR, 1-PROB_FLOOR)


def fit_anchor_base(x, y, g):
    """Identity-calibrated lean3 anchor (the fitted classifier, not a blend) on one proper role."""
    from v7_sota.release import configurations

    _, cfg = configurations()
    return _lean_bases(x, y, g, x, 'positive_panel', 0, cfg['diagnosis'])[:, 0]


def mix_balance(anchor, balance, weight):
    """Positive convex mixture of the anchor and the balance base; w=0 is exactly the anchor."""
    a, b = np.asarray(anchor, float), np.asarray(balance, float)
    if a.shape != b.shape or not 0. < weight <= 1. or not np.all((a > 0) & (a < 1) & (b > 0) & (b < 1)):
        raise ValueError('balance mixture needs aligned interior probabilities and a positive weight')
    return (1.-weight)*a+weight*b


def fit_temperature_proper(scores, y, g, folds, eval_tickets, eval_folds, bounds, penalty):
    """Recipient log-loss temperature fitted on proper-role out-of-fold probabilities only.

    The evaluation role contributes no labels, scores or fold identity to the fit. Fewer than
    two genuine proper folds, or a temperature bank without an interior minimum, records an
    explicit identity/unsupported fallback instead of raising.
    """
    s = np.asarray(scores, float)
    y = np.asarray(y)
    g, f = np.asarray(g), np.asarray(folds)
    e = np.asarray(eval_tickets)
    ef = np.asarray(eval_folds)
    if np.intersect1d(g, e).size:
        raise ValueError('temperature calibration received an evaluation ticket: overlap')
    if s.shape != y.shape or g.shape != y.shape or f.shape != y.shape or not np.isin(y, [0, 1]).all():
        raise ValueError('temperature calibration requires aligned proper rows')
    if ef.shape != e.shape:
        raise ValueError('evaluation tickets and folds must align')
    q, _ = _recipient_q(g)
    result = {'status': 'identity_fallback', 'value': 1., 'folds': 0, 'objective': None}
    levels = np.unique(f)
    if levels.size < 2 or np.unique(y).size < 2:
        result['reason'] = 'insufficient_proper_folds'
        return result
    z = logit(np.clip(s, PROB_FLOOR, 1.-PROB_FLOOR))
    lo, hi = float(bounds[0]), float(bounds[1])

    def objective(a):
        return _log_loss(y, expit(a*z), q)+penalty*(a-1.)**2
    res = minimize_scalar(objective, bounds=(lo, hi), method='bounded')
    if not res.success or not np.isfinite(res.x):
        raise ArithmeticError('temperature calibration did not converge on proper folds')
    value = float(min((lo, hi, float(res.x)), key=objective))
    result.update(status='measured', value=value, folds=int(levels.size), objective=float(objective(value)))
    return result


@dataclass(frozen=True)
class BaseScores:
    p: np.ndarray
    ell: np.ndarray

    @classmethod
    def from_probabilities(cls, values):
        p = np.asarray(values, float)
        if p.ndim != 2 or not np.all((p > 0.) & (p < 1.)):
            raise ValueError('base scores must be interior probabilities on aligned columns')
        return cls(p, logit(p))


def _v2_probability_blend(x, y, g, ev, ev_g, assay_scale, seed, opts):
    def scores(a, out, ids):
        if len(out) != len(ids) or np.intersect1d(g[a], ids).size:
            raise ValueError('diagnosis base fit crossed a recipient boundary')
        return BaseScores.from_probabilities(_lean_bases(x[a], y[a], g[a], out, assay_scale, seed, opts))

    x, y, g, ev, ev_g = map(np.asarray, (x, y, g, ev, ev_g))
    if y.ndim != 1 or g.shape != y.shape or len(x) != len(y) or ev_g.shape != (len(ev),):
        raise ValueError('diagnosis rows must carry aligned recipient tickets')
    if np.intersect1d(g, ev_g).size:
        raise ValueError('diagnosis fit crossed an outer recipient boundary')
    if opts['blend_calibration'] != 'identity' or opts['blend_balance_base']:
        raise ValueError('the locked primary blend is identity-calibrated lean3')
    prior = np.asarray(opts['blend_prior'], float)
    tau, folds = opts['blend_tau'], opts['blend_gain_folds']
    if prior.shape != (3,) or not np.all(prior > 0.) or tau <= 0. or folds < 2:
        raise ValueError('invalid probability blend prior, gain scale or fold count')
    q, people = _recipient_q(g)
    meta = {'method': 'v2_probability_blend', 'proper_people': people, 'base_names': list(LEAN_NAMES),
            'calibrator': 'identity', 'calibration_intercept': 0., 'calibration_slope': 1.,
            'gain_folds': 0, 'stack_mode': 'probability_space', 'selection_status': 'insufficient_gain_support'}
    if np.unique(y).size < 2:
        return np.full(len(ev), _prior(y, q)), np.array([1., 0., 0.]), dict(meta, method='smoothed_prior')

    probe = scores(np.arange(len(y)), ev, ev_g)
    if min(len(np.unique(g[y == k])) for k in (0, 1)) < folds:
        return probe.p[:, 0], np.array([1., 0., 0.]), meta
    try:
        parts = list(group_folds(y, g, folds, seed))
    except ValueError as exc:
        if 'class-supported folds' not in str(exc):
            raise
        return probe.p[:, 0], np.array([1., 0., 0.]), meta
    gains, loss_gains = [], []
    for a, b in parts:
        pred = scores(a, x[b], g[b])
        auc = np.array([roc_auc_score(y[b], col) for col in pred.p.T])
        wt = _group_weights(g[b])
        loss = np.array([_log_loss(y[b], col, wt) for col in pred.p.T])
        gains.append(auc - auc[0])
        loss_gains.append(loss[0] - loss)
    gain = np.mean(gains, axis=0)
    se = np.std(gains, axis=0, ddof=1) / len(gains)**.5
    weights = softmax(np.log(prior) + gain / np.hypot(se, tau))
    meta.update(selection_status='measured', gain_folds=len(parts), gain_auc=gain.tolist(), gain_auc_se=se.tolist(),
                diagnostic_log_loss_gain=np.mean(loss_gains, axis=0).tolist(), weights=weights.tolist())

    flat = _diagnostic_parts(y, g, opts['blend_flat_folds'], seed + 18)
    if len(flat) != opts['blend_flat_folds']:
        meta['temperature_sensitivity'] = {'status': 'blocked', 'reason': 'three flat class-supported folds unavailable'}
    else:
        oof, _ = _lean_oof(x, y, g, flat, assay_scale, seed + 252, opts)
        blend = oof @ weights
        z = logit(np.clip(blend, PROB_FLOOR, 1. - PROB_FLOOR))
        penalty = opts['blend_temp_penalty']
        def objective(a):
            return _log_loss(y, expit(a*z), q) + penalty*(a - 1.)**2
        bounds = opts['blend_temp_bounds']
        res = minimize_scalar(objective, bounds=bounds, method='bounded')
        if not res.success:
            raise ArithmeticError('development-only temperature sensitivity did not converge')
        slope = float(min((*bounds, res.x), key=objective))
        meta.update(min_oof_training_people=min(len(np.unique(g[a])) for a, _ in flat),
                    base_oof_fits=len(flat)+len(parts), development_log_loss=_log_loss(y, blend, q),
                    oof_base_log_loss={name: _log_loss(y, v, q) for name, v in zip(LEAN_NAMES, oof.T)},
                    temperature_sensitivity={'status': 'measured', 'slope': slope,
                                             'flat_oof_log_loss': _log_loss(y, expit(slope*z), q)})
    return probe.p @ weights, weights, meta


def _quantile_at_midrank(values, q):
    order = np.argsort(values, kind='stable')
    vals = values[order]
    total = q[order].sum()
    return float(vals[np.searchsorted(np.cumsum(q[order]), total / 2.)])


def _fit_logit_policy(z, y, q, lam):
    m = z.shape[1]
    w_grp = q / q.sum()
    ref = np.zeros(m); ref[0] = 1.

    def objective(v):
        s = z @ v
        loss = w_grp @ (np.logaddexp(0., s) - y * s) + .5 * lam * float((v - ref) @ (v - ref))
        grad = z.T @ (w_grp * (expit(s) - y)) + lam * (v - ref)
        return loss, grad
    fit = minimize(objective, ref, jac=True, method='SLSQP', bounds=[(0., 1.)] * m,
                   constraints={'type': 'eq', 'fun': lambda v: v.sum() - 1., 'jac': lambda v: np.ones(m)},
                   options={'ftol': 1e-12, 'maxiter': 200})
    if not fit.success or np.min(fit.x) < -1e-10 or abs(fit.x.sum() - 1.) > 1e-10:
        raise ArithmeticError('logit simplex policy did not converge to a feasible solution')
    v = np.maximum(fit.x, 0.)
    return v / v.sum()


def _fit_calibrator(s, y, q, prior, kind, opts):
    if kind == 'identity':
        return 0., 1.
    base = logit(np.clip(prior, PROB_FLOOR, 1 - PROB_FLOOR))
    w = q / q.sum()
    lo, hi = opts['meta_slope_bounds']
    def objective(u):
        a, b = u
        eta = base + a + b * (s - base)
        rank = w * (expit(eta) - y)
        return (w @ (np.logaddexp(0., eta) - y * eta) + .05 * a * a + .10 * (b - 1.) ** 2,
                np.array([rank.sum() + .10 * a, (s - base) @ rank + .20 * (b - 1.)]))
    bounds = [(0., 0.), (lo, hi)] if kind == 'temperature' else [(None, None), (lo, hi)]
    fit = minimize(objective, np.array([0., 1.]), jac=True, method='L-BFGS-B', bounds=bounds,
                   options={'ftol': 1e-12, 'gtol': 1e-8, 'maxiter': 300})
    if not fit.success:
        raise ArithmeticError('logit calibrator did not converge')
    return float(fit.x[0]), float(fit.x[1])


def _policy_probabilities(z, y, q, test, prior, prior_test, l2, margin, calibrator, opts, *,
                          rel_window=None, slope_bounds=None, report=False):
    w_grp = q / q.sum()
    losses = np.array([-(w_grp @ (y * np.log(c) + (1 - y) * np.log1p(-c))) for c in z.T])
    prior_loss = float(-(w_grp @ (y * np.log(prior) + (1 - y) * np.log1p(-prior))))
    best = float(losses.min())
    rel = max(2 * float(margin), opts['skill_relative_window']) if rel_window is None else float(rel_window)
    keep = [0]
    for j in np.argsort(losses, kind='stable'):
        if j and losses[j] + margin < prior_loss and losses[j] <= best + rel + 1e-12 and \
                not any(np.allclose(z[:, j], z[:, k], rtol=0, atol=1e-12) for k in keep):
            keep.append(int(j))
    keep = np.asarray(keep, int)
    v = _fit_logit_policy(z[:, keep], y, q, float(l2)) if len(keep) > 1 else np.ones(1)
    score = z[:, keep] @ v
    local = opts if slope_bounds is None else dict(opts, meta_slope_bounds=slope_bounds)
    shift, slope = _fit_calibrator(score, y, q, prior, calibrator, local)
    base = logit(np.clip(prior_test, PROB_FLOOR, 1 - PROB_FLOOR))
    p = np.clip(expit(base + shift + slope * (test[:, keep] @ v - base)), PROB_FLOOR, 1 - PROB_FLOOR)
    if report:
        weights = np.zeros(z.shape[1])
        weights[keep] = v
        return p, len(keep), weights, shift, slope
    return p, len(keep)


def _choose_meta(policies, y, g):
    from .sets import component_mean
    q, _ = _recipient_q(g)
    vals = np.column_stack([p['values'] for p in policies])
    clipped = np.clip(vals, PROB_FLOOR, 1 - PROB_FLOOR)
    reward = -xlogy(y[:, None], clipped) - xlogy(1 - y[:, None], 1 - clipped)
    by_person = component_mean(reward, g)
    avg = by_person.mean(0)
    j_best = int(avg.argmin())
    se = (by_person - by_person[:, j_best, None]).std(0, ddof=1) / np.sqrt(len(by_person))
    options = np.flatnonzero(avg <= avg[j_best] + .5 * se + 1e-12)
    brier = np.array([np.average((p['values'] - y) ** 2, weights=q) for p in policies])

    def priority(i):
        p = policies[i]
        return (0 if p['retained'] == 1 else 1,
                0 if p['calibrator'] == 'identity' else (1 if p['calibrator'] == 'temperature' else 2),
                p['retained'], -p['l2'], -p['margin'], brier[i], i)
    chosen = min(options, key=priority)
    out = dict(policies[chosen])
    out['index'] = int(chosen)
    out['anchor'] = bool(out['retained'] == 1)
    return out


def _insufficient_anchor(y, g, ev, assay_scale, opts, seed, people):
    q, _ = _recipient_q(g)
    return np.full(len(ev), _prior(y, q)), np.r_[1., np.zeros(2)], {
        'method': 'nested_logit_stack', 'proper_people': people, 'selection_status': 'insufficient_nested_support',
        'base_oof_fits': 0, 'meta_base_fits': 0, 'calibration_intercept': 0., 'calibration_slope': 1.,
        'l2_logits': 0., 'stack_mode': 'anchor_only', 'base_skill_margin': 0., 'calibrator': 'identity',
        'retained_bases': 0, 'double_nested_eligible': False, 'development_log_loss': 0.,
        'oof_base_log_loss': {}}


def _nested_logit_probabilities(x, y, g, ev, assay_scale, seed, opts):
    people = len(np.unique(g))
    parts = _diagnostic_parts(y, g, opts['nested_folds'], seed + 19)
    if not parts:
        return _insufficient_anchor(y, g, ev, assay_scale, opts, seed, people)
    meta_people = [len(np.unique(g[a])) for a, _ in parts]
    if min(meta_people) < opts['double_nested_min_people']:
        return _insufficient_anchor(y, g, ev, assay_scale, opts, seed, people)
    eligible = ('identity', 'temperature', 'platt')
    policies = [{'l2': l2, 'margin': margin, 'calibrator': cal}
                for l2 in opts['nested_stack_l2'] for margin in opts['skill_margins'] for cal in eligible]
    cv_vals = np.empty((len(y), len(policies)))
    retained = np.zeros(len(policies), int)
    # The nested base OOF and probe matrices depend only on the meta split index, never the policy:
    # build them once per meta split (SPEC nested-data-flow step 1) and reuse across the whole grid.
    precomputed = []
    fits = 0
    for p_idx, (a, b) in enumerate(parts):
        nested = _diagnostic_parts(y[a], g[a], opts['nested_folds'], seed + 253 + p_idx)
        if not nested:
            raise ValueError('insufficient nested base support inside a meta-training split')
        fits += len(nested) + 1
        z, prior = _lean_oof(x[a], y[a], g[a], nested, assay_scale, seed + 253 + p_idx, opts)
        probe = _lean_bases(x[a], y[a], g[a], x[b], assay_scale, seed + 427 + p_idx, opts)
        qa, _ = _recipient_q(g[a])
        precomputed.append((b, z, y[a], qa, probe, prior, _prior(y[a], qa)))
    for p_idx, pol in enumerate(policies):
        for (b, z, ya, qa, probe, prior, prior_all) in precomputed:
            cv_vals[b, p_idx], kept = _policy_probabilities(z, ya, qa, probe, prior, prior_all,
                                                            pol['l2'], pol['margin'], pol['calibrator'], opts)
            retained[p_idx] = max(retained[p_idx], kept)
    for i, pol in enumerate(policies):
        policies[i] = dict(pol, values=cv_vals[:, i], retained=int(retained[i]))
    chosen = _choose_meta(policies, y, g)
    pol = policies[chosen['index']]
    final_parts = _diagnostic_parts(y, g, opts['oof_folds'], seed + 253)
    z, prior = _lean_oof(x, y, g, final_parts, assay_scale, seed + 253, opts)
    probe = _lean_bases(x, y, g, ev, assay_scale, seed + 427, opts)
    q, _ = _recipient_q(g)
    p, kept, weights, shift, slope = _policy_probabilities(z, y, q, probe, prior, _prior(y, q), pol['l2'], pol['margin'],
                                                          pol['calibrator'], opts, report=True)
    return p, weights, {
        'method': 'nested_logit_stack', 'proper_people': people,
        'min_oof_training_people': min(len(np.unique(g[a])) for a, _ in final_parts),
        'base_oof_fits': len(final_parts) + fits, 'meta_base_fits': fits,
        'calibration_intercept': shift, 'calibration_slope': slope,
        'l2_logits': float(pol['l2']), 'stack_mode': 'logit_simplex',
        'base_skill_margin': float(pol['margin']), 'calibrator': pol['calibrator'],
        'retained_bases': int(kept),
        'double_nested_eligible': bool(people >= opts['double_nested_min_people']),
        'development_log_loss': float(-np.average(
            y * np.log(np.clip(pol['values'], PROB_FLOOR, 1 - PROB_FLOOR)) +
            (1 - y) * np.log1p(-np.clip(pol['values'], PROB_FLOOR, 1 - PROB_FLOOR)), weights=q)),
        'oof_base_log_loss': {f'lean{j}': float(-(np.average(
            y * np.log(v) + (1 - y) * np.log1p(-v), weights=q))) for j, v in enumerate(z.T)}}


def _selected_features(z,y,g,seed,opts):
    gen = np.random.default_rng(seed)
    ids = np.unique(g)
    n = max(2, int(np.ceil(opts['stability_fraction']*len(ids))))
    size = min(opts['features'], z.shape[1])
    vote = np.zeros(z.shape[1])
    strength = np.zeros_like(vote)
    for _ in range(opts['stability_repeats']):
        selected = gen.choice(ids,n,replace=False)
        known = np.isin(g,selected)
        if np.unique(y[known]).size < 2:
            continue
        diff = abs(np.average(z[known&(y==1)],axis=0,weights=_group_weights(g[known&(y==1)]))-
                   np.average(z[known&(y==0)],axis=0,weights=_group_weights(g[known&(y==0)])))
        vote[np.argsort(-diff,kind='stable')[:size]] += 1
        strength += diff
    if not vote.any():
        return np.empty(0,int)
    return np.lexsort((-strength,-vote))[:size]


def _bases(x,y,g,ev,counts,seed,ps,opts):
    mode = 'log' if counts else 'native'
    kernel = KernelFit(x,mode+'_ridge',ps)
    ridge = _logistic(kernel.training,y,5.).predict_proba(kernel.embed(ev))[:,1]
    w = _group_weights(g)
    z, p = transform_assay(x,mode,ps), transform_assay(ev,mode,ps)
    mu = np.average(z,axis=0,weights=w)
    var = np.average((z-mu)**2,axis=0,weights=w)
    pooled = np.median(var[var>0]) if (var>0).any() else 1.
    pooling = opts['variance_pooling']
    scale = np.sqrt((1-pooling)*var + pooling*max(pooled, 1e-8))
    z,p = np.clip((z-mu)/scale,-6,6),np.clip((p-mu)/scale,-6,6)
    keep = _selected_features(z,y,g,seed,opts)
    elastic = ridge if not len(keep) else LogisticRegression(solver='saga',C=opts['elastic_c'],l1_ratio=opts['l1_ratio'],
                            random_state=seed,max_iter=4000,tol=1e-5).fit(z[:,keep],y,sample_weight=w).predict_proba(p[:,keep])[:,1]
    dim = np.sqrt(z.shape[1])
    shrink = LogisticRegression(C=opts['log_shrinkage_c'],solver='lbfgs',max_iter=600,tol=1e-8)
    shrink.fit(z/dim,y,sample_weight=w)
    clr = ridge
    if counts:
        kernel = KernelFit(x,'clr_ridge',ps)
        clr = _logistic(kernel.training,y,5.).predict_proba(kernel.embed(ev))[:,1]
    return np.c_[ridge,elastic,shrink.predict_proba(p/dim)[:,1],clr]


def _log_loss(y, p, w):
    p = np.clip(p,PROB_FLOOR,1-PROB_FLOOR)
    return float(np.average(-xlogy(y,p)-xlogy(1-y,1-p),weights=w))


def _stack(p,y,g,penalty):
    w = _group_weights(g)/len(g)
    # Floor the inputs, not the mixture, so the loss stays smooth in the logits.
    p = np.clip(p,PROB_FLOOR,1-PROB_FLOOR)
    likelihood = np.where(y[:,None] == 1,p,1-p)

    def objective(u):
        v = softmax(u)
        q = likelihood @ v
        grad = likelihood.T @ (-w/q)
        return (-w @ np.log(q) + penalty*(u@u),
                v*(grad - v@grad) + 2*penalty*u)

    fit = minimize(objective,np.zeros(p.shape[1]),jac=True,method='L-BFGS-B',
                   options={'ftol':1e-11,'gtol':1e-8})
    if not fit.success:
        raise ArithmeticError(f'proper-loss probability stack did not converge: {fit.message}')
    return softmax(fit.x)


def _calibration(p,y,g,penalties):
    z = np.c_[np.ones(len(p)),logit(np.clip(p,PROB_FLOOR,1-PROB_FLOOR))]
    w = _group_weights(g)/len(g)
    ref = np.array([0.,1.])
    penalty = np.asarray(penalties)

    def objective(v):
        s = z@v
        err = v-ref
        return (w@(np.logaddexp(0.,s)-y*s)+np.sum(penalty*err**2),
                z.T@(w*(expit(s)-y))+2*penalty*err)

    fit = minimize(objective,ref,jac=True,method='L-BFGS-B',bounds=[(None,None),(0.,None)])
    if not fit.success:
        raise ArithmeticError(f'OOF calibration did not converge: {fit.message}')
    return fit.x


def fold_probabilities(x,y,g,eval_x,counts,seed,ps,opts):
    ids = np.unique(g)
    small = len(ids)<opts['small_development_people']
    if any(np.unique(g[y==c]).size<2 for c in (0,1)):
        kernel = KernelFit(x,('log' if counts else 'native')+'_ridge',ps)
        base = _logistic(kernel.training,y,5.).predict_proba(kernel.embed(eval_x))[:,1]
        weights = np.zeros(len(BASES))
        weights[0] = 1.
        return base,weights,{'method':'c5_no_oof_class_support','proper_people':int(len(ids))}
    if small:
        parts = [(np.flatnonzero(g!=i),np.flatnonzero(g==i)) for i in ids]
    else:
        parts = list(group_folds(y,g,opts['oof_folds'],seed))
    oof = np.empty((len(y),len(BASES)))
    seen = np.zeros(len(y),int)
    for j,(a,b) in enumerate(parts):
        oof[b] = _bases(x[a],y[a],g[a],x[b],counts,seed+j+1,ps,opts)
        seen[b] += 1
    if not np.all(seen==1):
        raise AssertionError('OOF needs one and only one prediction per development row')
    weight = _stack(oof,y,g,opts['stack_penalty'])
    shift,slope = _calibration(oof@weight,y,g,opts['calibration_penalties'])
    base = _bases(x,y,g,eval_x,counts,seed,ps,opts)@weight
    p = expit(shift+slope*logit(np.clip(base,PROB_FLOOR,1-PROB_FLOOR)))
    return p,weight,{'method':'single_loo_stack' if small else 'single_grouped_oof_stack',
                     'proper_people':int(len(ids)), 'min_oof_training_people':min(len(np.unique(g[a])) for a,_ in parts),
                     'base_oof_fits':len(parts), 'calibration_intercept':float(shift), 'calibration_slope':float(slope),
                     'oof_base_log_loss':{k:_log_loss(y,v,_group_weights(g)) for k,v in zip(BASES,oof.T)}}


EXPANDED = (*BASES,'native_shrink','rbf_gram','cosine_gram','rank_probit','pam','moderated_elastic',
            'sparse_contrast','rbf_logistic','cosine_logistic')


def _spectral_gram(z,q,pop):
    n,d = pop.shape
    a = pop/np.sqrt(n)
    gram = a@a.T
    mu = float(np.trace(gram)/d)
    if mu<=0:
        return z@z.T,q@z.T
    s2 = float(np.square(gram).sum())
    delta = max(0.,s2-d*mu**2)
    beta = max(0.,float(np.square(np.diag(gram)).sum()-s2/n))
    shrink = 1. if delta==0 else np.clip(beta/delta,0.,1.)
    lam = max(1e-6,float(shrink))*mu
    correction = (1.-shrink)*np.linalg.solve(lam*np.eye(n)+(1.-shrink)*gram,a@z.T)
    zt = z.T-a.T@correction
    return (z@zt)/lam,(q@zt)/lam


def _unique_supported(p,y,g,prior,tolerance,*,rel_window=None):
    w = _group_weights(g)
    base = _log_loss(y,prior,w)
    losses = np.array([_log_loss(y,col,w) for col in p.T])
    best = float(losses.min())
    rel_cap = best + (max(2.*tolerance, .035) if rel_window is None else float(rel_window))
    idx = []
    for j,col in enumerate(p.T):
        if any(np.allclose(col,p[:,k],rtol=0,atol=1e-12) for k in idx):
            continue
        if np.std(col)>.015 and losses[j]+tolerance<base and losses[j]<=rel_cap+1e-12:
            idx.append(j)
    if not idx:
        idx = [int(np.argmin(losses))]
    return np.asarray(idx,int)


def _krr(k,q,y,w,penalty):
    norm = max(float(np.mean(np.diag(k))),1e-8)
    center = np.average(y,weights=w)
    b = np.linalg.solve((k+k.T)/(2*norm)+penalty*np.diag(1./w),y-center)
    return np.clip(center+(q/norm)@b,.005,.995)


def _rank_probit(x,q):
    from scipy.special import ndtri

    # O(n * D) exact midrank normal-scores transform with vectorized run-start/run-end tie handling
    n, d = x.shape
    order = np.argsort(x, axis=0, kind='mergesort')
    sorted_x = np.take_along_axis(x, order, axis=0)
    idx_grid = np.broadcast_to(np.arange(n, dtype=int)[:, None], (n, d))
    diff_adj = sorted_x[1:] != sorted_x[:-1]
    start_mask = np.vstack((np.ones((1, d), bool), diff_adj))
    end_mask = np.vstack((diff_adj, np.ones((1, d), bool)))
    run_start = np.maximum.accumulate(np.where(start_mask, idx_grid, 0), axis=0)
    run_end = np.minimum.accumulate(np.where(end_mask, idx_grid, n - 1)[::-1], axis=0)[::-1]
    mid_sorted = (.5 * (run_start + run_end) + 1.) / (n + 1.)
    a = np.empty((n, d), dtype=float)
    np.put_along_axis(a, order, ndtri(mid_sorted), axis=0)
    m = len(q)
    b = np.empty((m, d), dtype=float)
    for r_i in range(m):
        row = q[r_i]
        lt = (sorted_x < row[None, :]).sum(0)
        le = (sorted_x <= row[None, :]).sum(0)
        b[r_i] = ndtri((.5 * (lt + le) + .5) / (n + 1.))
    return a, b


def _person_profiles(z,y,g):
    ids,inv = np.unique(g,return_inverse=True)
    count = np.bincount(inv)
    means = np.zeros((len(ids),z.shape[1]))
    np.add.at(means,inv,z)
    label = np.bincount(inv,weights=y)/count
    return means/count[:,None],label


def _shrunken_and_moderated(people,label,z,q,y,w,opts,seed,fallback):
    from scipy.optimize import brentq
    from scipy.special import digamma, polygamma

    c0, c1 = y==0, y==1
    if not c0.any() or not c1.any() or len(people)<3:
        return fallback,fallback
    w0, w1 = w[c0], w[c1]
    n = np.array([float(w0.sum()), float(w1.sum())])
    n_people = float(len(people))
    scale_eff = n_people / max(n.sum(), 1e-8)
    n_eff = np.maximum(n * scale_eff, 1.05)
    n0 = float(n_eff.sum())
    df = max(1., n_people - 2.)
    mu = np.stack([np.average(z[c0], axis=0, weights=w0), np.average(z[c1], axis=0, weights=w1)])
    resid = z - mu[y.astype(int)]
    v = (w[:, None] * np.square(resid)).sum(0) * scale_eff / df
    sd = np.sqrt(np.maximum(v, 0.))
    stab = max(1e-6, float(np.median(sd[sd>0]))) if (sd>0).any() else 1.
    s = sd + stab
    m = np.sqrt(np.maximum(1./n_eff - 1./n0, 1e-6))[:, None] * s
    center = (n_eff @ mu) / n0
    d = (mu - center) / m
    shrunk = center + m * np.sign(d) * np.maximum(abs(d) - opts['pam_threshold'], 0.)
    diff = ((q - shrunk[0])**2 - (q - shrunk[1])**2) @ (.5 / s**2)
    # Scale high-dimensional diagonal LDA log-odds by active probe count so probabilities stay calibrated.
    active = max(1., float(np.sum(abs(shrunk[1] - shrunk[0]) > 0)))
    pam_temp = max(1., np.sqrt(active / 4.))
    pam = expit(diff / pam_temp + np.log(n_eff[1] / n_eff[0]))
    ve = np.maximum(v, stab**2 * 1e-6)
    lv = np.log(ve) - digamma(df/2.) + np.log(df/2.)
    excess = float(lv.var() - polygamma(1, df/2.))
    if excess <= polygamma(1, 100.):
        df0 = 200.
    else:
        df0 = brentq(lambda f: polygamma(1, f/2.) - excess, .01, 200.)
    prior = np.exp(lv.mean() + digamma(df0/2.) - np.log(df0/2.))
    moderated = (df * v + df0 * prior) / (df + df0)
    stat = abs(mu[1] - mu[0]) / np.sqrt(np.maximum(moderated, 1e-12))
    keep = np.argsort(-stat, kind='stable')[:min(opts['features'], z.shape[1])]
    mod = LogisticRegression(C=opts.get('moderated_c', 1.5), solver='lbfgs',
                             max_iter=800, tol=1e-7).fit(z[:, keep]/np.sqrt(len(keep)), y, sample_weight=w)
    return pam, mod.predict_proba(q[:, keep]/np.sqrt(len(keep)))[:, 1]


def _expanded_bases(x,y,g,ev,counts,seed,ps,opts):
    from scipy.spatial.distance import cdist

    base = _bases(x,y,g,ev,counts,seed,ps,opts)
    mode = 'log' if counts else 'native'
    rel_mode = 'clr' if counts else mode
    a,b = transform_assay(x,mode,ps),transform_assay(ev,mode,ps)
    w = _group_weights(g)
    mu = np.average(a,axis=0,weights=w)
    var = np.average((a-mu)**2,axis=0,weights=w)
    spread = np.median(var[var>0]) if (var>0).any() else 1.
    scale = np.sqrt(.75*var+.25*spread)
    z,q = np.clip((a-mu)/scale,-7.,7.),np.clip((b-mu)/scale,-7.,7.)
    people,label = _person_profiles(z,y,g)
    center = people.mean(0)
    kt,kq = _spectral_gram(z-center,q-center,people-center)
    ridge = opts['kernel_ridge']
    spec = _krr(kt,kq,y,w,ridge)
    d = cdist(z,z,'sqeuclidean')
    bw = np.median(d[d>0]) if (d>0).any() else 1.
    rbf = _krr(np.exp(-d/bw),np.exp(-cdist(q,z,'sqeuclidean')/bw),y,w,ridge)
    z0 = z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-8)
    q0 = q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-8)
    cos = _krr(z0@z0.T,q0@z0.T,y,w,ridge)
    za,zb = _rank_probit(a,b)
    kf_c = opts['kernel_logistic_c']
    rk_gram = (za @ za.T) / max(za.shape[1], 1)
    rk_s, rk_u = np.linalg.eigh((rk_gram + rk_gram.T) / 2.)
    rk_keep = rk_s > max(1e-12, 1e-12 * rk_s[-1])
    if rk_keep.any():
        rk_dual = rk_u[:, rk_keep] / np.sqrt(rk_s[rk_keep])
        rank = LogisticRegression(C=kf_c, solver='lbfgs', max_iter=600, tol=1e-8).fit(
            rk_gram @ rk_dual, y, sample_weight=w).predict_proba(((zb @ za.T) / max(za.shape[1], 1)) @ rk_dual)[:, 1]
    else:
        rank = base[:, 0]
    pam,mod = _shrunken_and_moderated(people,label,z,q,y,w,opts,seed,base[:,0])
    # Exact v6 variance-shrunk sparse contrast + CLR/native shrinkage kernel + log-odds RBF/Cosine kernel classifiers
    ra, rb = transform_assay(x, rel_mode, ps), transform_assay(ev, rel_mode, ps)
    rmu = ra.mean(0)
    rvar = ra.var(0)
    rpool = max(1e-8, float(np.median(rvar[rvar>0]))) if (rvar>0).any() else 1.
    rz = (ra - rmu) / np.sqrt(.5*rvar + .5*rpool)
    rq = (rb - rmu) / np.sqrt(.5*rvar + .5*rpool)
    c0, c1 = y==0, y==1
    diff = np.abs(rz[c1].mean(0) - rz[c0].mean(0))
    n_keep = max(8, min(128, int(np.sqrt(rz.shape[1]))))
    s_keep = np.argsort(-diff, kind='stable')[:n_keep]
    sparse = _logistic(rz[:, s_keep]/np.sqrt(len(s_keep)), y, 5.).predict_proba(rq[:, s_keep]/np.sqrt(len(s_keep)))[:, 1]
    sparse_blend = .5 * base[:, 0] + .5 * sparse
    kf_rbf = KernelFit(x, mode+'_rbf', ps)
    rbf_log = LogisticRegression(C=kf_c, solver='lbfgs', max_iter=600, tol=1e-8).fit(
        kf_rbf.training, y, sample_weight=w).predict_proba(kf_rbf.embed(ev))[:, 1]
    kf_cos = KernelFit(x, mode+'_cosine', ps)
    cos_log = LogisticRegression(C=kf_c, solver='lbfgs', max_iter=600, tol=1e-8).fit(
        kf_cos.training, y, sample_weight=w).predict_proba(kf_cos.embed(ev))[:, 1]
    return np.c_[base,spec,rbf,cos,rank,pam,mod,sparse_blend,rbf_log,cos_log]


def _diagnostic_parts(y,g,k,seed):
    ids = np.unique(g)
    supported = min(len(np.unique(g[y==a])) for a in (0,1))
    if supported<2:
        return []
    n = min(k,supported,len(ids))
    try:
        return list(group_folds(y,g,n,seed))
    except ValueError as e:
        if 'class-supported folds' not in str(e):
            raise
        parts = [(np.flatnonzero(g!=i),np.flatnonzero(g==i)) for i in ids]
        return parts if all(np.unique(y[a]).size==2 for a,_ in parts) else []


def _diagnostic_oof(x,y,g,parts,counts,seed,ps,opts):
    p = np.empty((len(y),len(EXPANDED)))
    prior = np.empty(len(y))
    cover = np.zeros(len(y),int)
    for j,(a,b) in enumerate(parts):
        if np.intersect1d(g[a],g[b]).size:
            raise ValueError('diagnosis base fit crossed a person boundary')
        p[b] = _expanded_bases(x[a],y[a],g[a],x[b],counts,seed+j,ps,opts)
        w = _group_weights(g[a])
        prior[b] = (w@y[a]+.5)/(w.sum()+1.)
        cover[b] += 1
    if (cover!=1).any():
        raise AssertionError('each row needs one genuinely out-of-person prediction')
    return p,prior


def _meta_policy(oof,prior,y,g,test,policy,opts,*,rel_window=None):
    penalty,margin,kind = policy
    keep = _unique_supported(oof,y,g,prior,margin,rel_window=rel_window)
    if penalty=='top1':
        w_grp = _group_weights(g)
        best_local = int(np.argmin([_log_loss(y,oof[:,k],w_grp) for k in keep]))
        keep = keep[[best_local]]
        weights = np.ones(1)
    else:
        weights = _stack(oof[:,keep],y,g,float(penalty)) if len(keep)>1 else np.ones(1)
    pred = test[:,keep]@weights
    score = oof[:,keep]@weights
    if kind=='platt':
        shift,slope = _calibration(score,y,g,opts['calibration_penalties'])
    elif kind=='temperature':
        from scipy.optimize import minimize_scalar

        logodds = logit(np.clip(score,PROB_FLOOR,1-PROB_FLOOR))
        w = _group_weights(g)
        r = minimize_scalar(lambda a:_log_loss(y,expit(a*logodds),w)+.08*(a-1.)**2,bounds=(.20,4.),method='bounded')
        if not r.success:
            raise ArithmeticError('temperature calibration did not converge')
        shift,slope = 0.,r.x
    else:
        shift,slope = 0.,1.
    full = np.zeros(oof.shape[1]); full[keep] = weights
    return expit(shift+slope*logit(np.clip(pred,PROB_FLOOR,1-PROB_FLOOR))),full,float(shift),float(slope)


def _nested_probabilities(x,y,g,ev,counts,seed,ps,opts,assay_scale=None,*,eval_groups=None):
    n_people = len(np.unique(g))
    if n_people >= opts['small_development_people']:
        if eval_groups is None:
            raise ValueError('large-lane scoring needs outer recipient tickets')
        return _v2_probability_blend(x,y,g,ev,eval_groups,assay_scale or _default_assay(counts),seed,opts)
    from itertools import product

    parts = _diagnostic_parts(y,g,opts['oof_folds'],seed)
    if not parts:
        p,z,r = fold_probabilities(x,y,g,ev,counts,seed,ps,opts)
        return p,np.r_[z,np.zeros(len(EXPANDED)-len(z))],r
    z,prior = _diagnostic_oof(x,y,g,parts,counts,seed+253,ps,opts)
    probe = _expanded_bases(x,y,g,ev,counts,seed+427,ps,opts)
    w_grp = _group_weights(g)

    # Small-recipient regime (< small_development_people): tight pruning + variance-moderated L2 stack avoids p >> n noise!
    margin = max(opts['skill_margins'])
    penalty = opts['stack_penalty']
    keep_idx = _unique_supported(z,y,g,prior,margin)
    if len(keep_idx) < 3:
        losses = np.array([_log_loss(y,col,w_grp) for col in z.T])
        order = np.argsort(losses, kind='stable')
        extra = list(keep_idx)
        for cand in order:
            if cand not in extra and np.std(z[:, cand]) > .015 and not any(np.allclose(z[:, cand], z[:, k], rtol=0, atol=1e-12) for k in extra):
                extra.append(int(cand))
            if len(extra) >= 3:
                break
        keep_idx = np.asarray(extra, int)
    family_map = {
        'c5_logistic': 'linear_ridge', 'variance_shrunk_logistic': 'linear_shrink',
        'clr_logistic': 'clr_ridge', 'native_shrink': 'spectral_shrink',
        'rbf_gram': 'nonlinear_kernel', 'cosine_gram': 'nonlinear_kernel',
        'rbf_logistic': 'nonlinear_kernel', 'cosine_logistic': 'nonlinear_kernel',
        'rank_probit': 'rank_kernel', 'pam': 'centroid',
        'moderated_elastic': 'sparse_screen', 'stability_screened_elasticnet': 'sparse_screen',
        'sparse_contrast': 'sparse_contrast',
    }
    sub_losses = np.array([_log_loss(y, z[:, k], w_grp) for k in keep_idx])
    seen_fam = set()
    diverse_idx = []
    for pos in np.argsort(sub_losses, kind='stable'):
        if len(diverse_idx) >= 5:
            break
        k = int(keep_idx[pos])
        fam = family_map.get(EXPANDED[k], str(k))
        if fam in seen_fam:
            continue
        seen_fam.add(fam)
        diverse_idx.append(k)
    keep_idx = np.asarray(diverse_idx, int)
    fold_losses = np.array([[_log_loss(y[b], z[b, k], _group_weights(g[b])) for k in keep_idx] for _, b in parts])
    fold_aucs = np.array([[roc_auc_score(y[b], z[b, k]) if np.unique(y[b]).size==2 else .5 for k in keep_idx] for _, b in parts])
    ref_loss = np.median(fold_losses, axis=1, keepdims=True)
    ref_auc = np.median(fold_aucs, axis=1, keepdims=True)
    gains = .6 * (ref_loss - fold_losses) + .5 * (fold_aucs - ref_auc)
    se = gains.std(0, ddof=1) / max(1., len(parts) ** .5) if len(parts) > 1 else np.zeros(len(keep_idx))
    t_weights = softmax(gains.mean(0) / np.hypot(se, .02))
    opt_weights = _stack(z[:, keep_idx], y, g, max(penalty, .01)) if len(keep_idx) > 1 else np.ones(1)
    weights = .45 * t_weights + .55 * opt_weights
    weights /= weights.sum()
    oof_score = z[:, keep_idx] @ weights
    w = np.zeros(z.shape[1]); w[keep_idx] = weights
    p = np.clip(probe[:, keep_idx] @ weights, PROB_FLOOR, 1 - PROB_FLOOR)
    return p,w,{'method':'pruned_grouped_stack','proper_people':n_people,
                'min_oof_training_people':min(len(np.unique(g[a])) for a,_ in parts),
                'base_oof_fits':len(parts),'meta_base_fits':len(parts),
                'calibration_intercept':0.,'calibration_slope':1.,
                'l2_logits':float(penalty),'stack_mode':'variance_moderated_l2',
                'base_skill_margin':float(margin),'calibrator':'identity',
                'double_nested_eligible':bool(n_people >= opts['double_nested_min_people']),
                'development_log_loss':_log_loss(y,np.clip(oof_score,PROB_FLOOR,1-PROB_FLOOR),w_grp),
                'oof_base_log_loss':{k:_log_loss(y,v,w_grp) for k,v in zip(EXPANDED,z.T)}}


def _auc_decomposition(y, scores, folds):
    y, p, f = map(np.asarray, (y, scores, folds))
    if y.ndim != 1 or p.shape != y.shape or f.shape != y.shape:
        raise ValueError('AUROC decomposition requires aligned fold tickets')
    pairs = int((y==1).sum()) * int((y==0).sum())
    pooled = float(roc_auc_score(y, p))
    within_pairs, concordance = 0, 0.
    for k in np.unique(f):
        use = f == k
        n = int((y[use]==1).sum()) * int((y[use]==0).sum())
        if n:
            within_pairs += n
            concordance += n * roc_auc_score(y[use], p[use])
    between = pairs * pooled - concordance
    cross_pairs = pairs - within_pairs
    return {'pooled_auc': pooled, 'within_pairs': within_pairs, 'between_pairs': cross_pairs,
            'within_auc': float(concordance/within_pairs) if within_pairs else None,
            'between_auc': float(between/cross_pairs) if cross_pairs else None,
            'within_contribution': float(concordance/pairs), 'between_contribution': float(between/pairs)}


def _diagnosis_gates(name, auc, brier, log_loss, gates):
    overrides = gates.get(name, {})
    auc_limit = max(overrides.get('auc_floor', 0.), auc['v6'] - gates['auc_margin'])
    brier_limit = min(overrides.get('brier_ceiling', 1.), brier['v6'] + gates['brier_margin'])
    ll_limit = log_loss['v6'] + gates['log_loss_margin']
    return {'auc_gate': auc['v7'] >= auc_limit, 'brier_gate': brier['v7'] <= brier_limit,
            'll_gate': log_loss['v7'] <= ll_limit,
            'thresholds': {'min_auc': auc_limit, 'max_brier': brier_limit, 'max_log_loss': ll_limit}}


def _lean3_temperature_proper(x, y, g, ev, assay, seed, opts):
    """Proper-only FPKM temperature challenger for the small GSE131179 lane.

    Mirrors the sandbox screen that selected it: gain weights over class-supported proper folds,
    then a bounded slope on three flat proper OOF folds. Only the evaluation matrix is scored;
    evaluation labels and tickets never enter any fit.
    """
    from scipy.optimize import minimize_scalar

    prior = np.asarray(opts['blend_prior'], float)
    probe = lambda w: np.clip(_lean_bases(x, y, g, ev, assay, seed, opts) @ (w / w.sum()),
                              PROB_FLOOR, 1-PROB_FLOOR)
    initial = probe(prior)
    parts = _diagnostic_parts(y, g, opts['blend_gain_folds'], seed)
    meta = {'recipe': 'lean3_temp_fpkm', 'status': 'fixed_prior_if_gain_unsupported', 'gain_folds': len(parts)}
    if len(parts) == opts['blend_gain_folds']:
        gains = []
        for a, b in parts:
            if np.intersect1d(g[a], g[b]).size:
                raise ValueError('temperature gain fit crossed a recipient boundary')
            pred = _lean_bases(x[a], y[a], g[a], x[b], assay, seed, opts)
            auc = np.array([roc_auc_score(y[b], col) for col in pred.T])
            gains.append(auc-auc[0])
        gain = np.array(gains)
        se = gain.std(0, ddof=1)/np.sqrt(len(gain))
        w = softmax(np.log(prior)+gain.mean(0)/np.hypot(se, opts['blend_tau']))
        meta.update(status='measured', weights=w.tolist())
    flat = _diagnostic_parts(y, g, opts['blend_flat_folds'], seed+18)
    weights = np.asarray(meta.get('weights', prior), float)
    if len(flat) != opts['blend_flat_folds']:
        meta['temperature'] = {'status': 'identity_if_temperature_unsupported', 'slope': 1.}
        return probe(weights), meta
    oof, _ = _lean_oof(x, y, g, flat, assay, seed+252, opts)
    z = logit(np.clip(oof @ np.asarray(meta.get('weights', opts['blend_prior'])), PROB_FLOOR, 1-PROB_FLOOR))
    q, _ = _recipient_q(g)
    penalty, bounds = opts['blend_temp_penalty'], opts['blend_temp_bounds']

    def objective(a):
        return _log_loss(y, expit(a*z), q)+penalty*(a-1.)**2
    res = minimize_scalar(objective, bounds=tuple(bounds), method='bounded')
    if not res.success:
        raise ArithmeticError('lean3 temperature challenger did not converge')
    slope = float(min((*bounds, float(res.x)), key=objective))
    meta['temperature'] = {'status': 'measured', 'slope': slope, 'folds': len(flat)}
    return expit(slope*logit(probe(weights))), meta


def _balance_mix_proper(dev_x, dev_y, dev_g, test_x, test_g, spec, anchor, *, variance_pooling=.5):
    """20% positive-weight balance mixture for the GSE230858 lane, with explicit fallback."""
    fit = fit_balance_base(dev_x, dev_y, dev_g,
                           spec={**spec, 'variance_pooling': float(variance_pooling)})
    meta = {'recipe': 'bal8_mix20', 'admission': fit['admission'], 'pairs': int(spec['pairs']),
            'weight': float(spec['balance_weight']), 'status': fit['admission']}
    if fit.get('admission') != 'admitted':
        meta['status'] = 'identity_lean3_if_not_admitted'
        meta['reason'] = fit.get('fallback_reason', '')
        return np.asarray(anchor, float), meta
    pb = predict_balance(fit, test_x, test_g)
    meta.update(lo=[int(v) for v in fit['lo']], hi=[int(v) for v in fit['hi']])
    return (1.-meta['weight'])*np.asarray(anchor, float)+meta['weight']*pb, meta


def diagnosis_benchmark(data, legacy, opts, primary_comparisons, assay_scale=None, *, cohort=None,
                        recipe=None, recipes=None):
    x,y,g = data.x,data.y,data.groups
    seed, ps = legacy['seed'], legacy['clr_pseudocount']
    assay = assay_scale or _default_assay(data.counts)
    recipe = recipe or 'identity_lean3'
    spec = (recipes or {}).get(cohort, {})
    if recipe not in {'identity_lean3', 'lean3_temp_fpkm', 'bal8_mix20', 'protected_native_array'}:
        raise ValueError('unknown diagnosis recipe: '+repr(recipe))
    if recipe == 'protected_native_array' and assay != 'native_array':
        raise ValueError('the protected native-array recipe cannot run on a relative assay')
    pred = np.empty((len(y),4))
    anchor_pred = np.empty(len(y))
    outer = np.full(len(y), -1, int)
    selection, w, fit_notes, recipe_notes = Counter(), [], [], []
    for f,(dev,test) in enumerate(group_folds(y,g,5,seed)):
        if np.intersect1d(g[dev],g[test]).size or (outer[test] >= 0).any():
            raise ValueError('outer diagnosis ticket reused')
        outer[test] = f
        p, weight, fit = _nested_probabilities(x[dev],y[dev],g[dev],x[test],data.counts,seed+f+1,ps,opts,
                                             assay_scale=assay, eval_groups=g[test])
        anchor = p.copy()
        recipe_meta = {'recipe': recipe, 'status': 'identity'}
        if recipe == 'lean3_temp_fpkm':
            candidate, recipe_meta = _lean3_temperature_proper(x[dev],y[dev],g[dev],x[test],assay,seed+f+1,opts)
        elif recipe == 'bal8_mix20':
            candidate, recipe_meta = _balance_mix_proper(x[dev],y[dev],g[dev],x[test],g[test],spec,p,
                                                         variance_pooling=opts['variance_pooling'])
        else:
            candidate = anchor
        if candidate.shape != (len(test),) or not np.all((candidate > 0.) & (candidate < 1.)):
            raise ValueError('v8.1 recipe produced probabilities outside the evaluating role')
        phase2 = (_nested_logit_probabilities(x[dev], y[dev], g[dev], x[test], assay, seed+f+1, opts)[0]
                  if len(np.unique(g[dev])) >= opts['small_development_people'] else p)
        selection[fit['method']] += 1
        if fit.get('temperature_sensitivity', {}).get('status') == 'measured':
            slope = fit['temperature_sensitivity']['slope']
            pt = expit(slope*logit(np.clip(p,PROB_FLOOR,1.-PROB_FLOOR)))
            fit['temperature_sensitivity']['held_out_delta_brier'] = float(np.mean((y[test]-pt)**2 - (y[test]-p)**2))
            fit['temperature_sensitivity']['held_out_delta_log_loss'] = (_log_loss(y[test],pt,_group_weights(g[test])) -
                                                                         _log_loss(y[test],p,_group_weights(g[test])))
        fit_notes.append(fit)
        recipe_notes.append(recipe_meta)
        weights = dict(zip(fit.get('base_names', EXPANDED), weight))
        w.append([weights.get(name, 0.) for name in (*EXPANDED, *LEAN_NAMES)])
        gains = []
        for a,b in group_folds(y[dev],g[dev],4,seed+f+1):
            z = _diagnostic_predict(x[dev[a]], y[dev[a]], x[dev[b]], data.counts, ps)
            auc = np.array([roc_auc_score(y[dev[b]],s) for s in z.T])
            gains.append(auc-auc[0])
        v6 = _diagnostic_predict(x[dev],y[dev],x[test],data.counts,ps)
        v = diagnostic_weights(gains,legacy['diagnostic_prior'],legacy['diagnostic_temperature'])
        pred[test] = np.c_[candidate,v6@v,v6[:,0],phase2]
        anchor_pred[test] = anchor
    if (outer < 0).any():
        raise ValueError('diagnosis did not score every outer recipient')
    groups = [np.flatnonzero(g==i) for i in np.unique(g)]
    rng = np.random.default_rng(seed+240)
    diff, brier_diff, loss_diff = [], [], []
    error = np.square(y[:,None]-pred)
    clipped = np.clip(pred,PROB_FLOOR,1-PROB_FLOOR)
    loss = -xlogy(y[:,None],clipped)-xlogy(1-y[:,None],1-clipped)
    component = np.stack([loss[i].mean(0) for i in groups])
    anchor_error = np.square(y-anchor_pred)
    anchor_loss = -xlogy(y,np.clip(anchor_pred,PROB_FLOOR,1-PROB_FLOOR))-xlogy(1-y,np.clip(1-anchor_pred,PROB_FLOOR,1-PROB_FLOOR))
    anchor_component = np.array([anchor_loss[i].mean() for i in groups])
    for _ in range(legacy['bootstraps']):
        draw = rng.integers(len(groups),size=len(groups))
        indices = np.concatenate([groups[i] for i in draw])
        bs, ls = error[indices].mean(0),component[draw].mean(0)
        brier_diff.append(bs[0]-bs[1:]); loss_diff.append(ls[0]-ls[1:])
        if 0 < y[indices].sum() < len(indices):
            res = np.array([roc_auc_score(y[indices],z[indices]) for z in pred.T])
            diff.append(res[0]-res[1:])
    keys = ('v7','v6','c5_logistic','phase2_replay')
    auc = {k:float(roc_auc_score(y,v)) for k,v in zip(keys,pred.T)}
    brier = {k:float(np.mean((y-v)**2)) for k,v in zip(keys,pred.T)}
    ll = {k:_log_loss(y,v,_group_weights(g)) for k,v in zip(keys,pred.T)}
    anchor = {'auc': float(roc_auc_score(y,anchor_pred)), 'brier': float(np.mean((y-anchor_pred)**2)),
              'component_weighted_log_loss': _log_loss(y,anchor_pred,_group_weights(g))}
    anchor_paired = []
    for _ in range(legacy['bootstraps']):
        draw = rng.integers(len(groups),size=len(groups))
        indices = np.concatenate([groups[i] for i in draw])
        if 0 < y[indices].sum() < len(indices):
            anchor_paired.append(roc_auc_score(y[indices],anchor_pred[indices]))
    return {'status':'measured','source_sha256':data.digest, 'people':len(groups),'specimens':len(y),'features':x.shape[1],
            'transform':('relative composition CLR (positive panel)' if assay=='positive_panel' else
                         'deposited native expression' if assay=='native_array' else 'protected small-lane FPKM transform'),
            'assay_scale':assay, 'recipe':recipe, 'recipe_folds':recipe_notes,
            'fit_folds':dict(selection),'fold_meta_fits':fit_notes,
            'mean_stack_weights':dict(zip((*EXPANDED,*LEAN_NAMES),np.mean(w,axis=0).tolist())),
            'anchor':anchor, 'anchor_auc_fold_bootstrap':([float(np.quantile(anchor_paired,.025)),
                                                          float(np.quantile(anchor_paired,.975))]
                                                         if len(anchor_paired)>1 else None),
            'auc':auc, 'brier':brier, 'component_weighted_log_loss':ll,
            'auc_decomposition':{k:_auc_decomposition(y,v,outer) for k,v in zip(keys,pred.T)},
            'gates':_diagnosis_gates(cohort,auc,brier,ll,opts['gates']),
            'paired_delta_ci95':dict(zip(keys[1:],np.quantile(diff,[.025,.975],axis=0).T.tolist())),
            'paired_brier_delta_ci95':dict(zip(keys[1:],np.quantile(brier_diff,[.025,.975],axis=0).T.tolist())),
            'paired_log_loss_delta_ci95':dict(zip(keys[1:],np.quantile(loss_diff,[.025,.975],axis=0).T.tolist())),
            'paired_delta_simultaneous_bonferroni':dict(zip(keys[1:],np.quantile(diff,[.025/primary_comparisons,1-.025/primary_comparisons],axis=0).T.tolist()))}
