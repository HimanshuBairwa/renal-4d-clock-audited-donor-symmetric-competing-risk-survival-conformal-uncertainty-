"""Proper-role-only compatibility offset diagnostic. Not an architecture candidate."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .events import daily_cif, day_exposure
from .survival import rates_to_daily

GRID = (0., .5, 1.)


def exposure_target(duration, offset, observed):
    """Working Poisson target with fixed exposure-adjusted log-rate offset."""
    dt, offset, d = (np.asarray(v, float) for v in (duration, offset, observed))
    if (dt.shape != offset.shape or dt.shape != d.shape or not np.isfinite(dt).all()
            or (dt < 0.).any() or not np.isfinite(offset).all() or not np.isin(d, [0., 1.]).all()):
        raise ValueError('invalid Poisson offset arrays')
    use = dt > 0.
    if d[~use].any():
        raise ValueError('event has no exposure in the registered working Poisson grid')
    weight = dt[use]*np.exp(offset[use])
    if not np.isfinite(weight).all() or (weight <= 0.).any():
        raise ValueError('unsupported effective exposure under the log-rate offset')
    return use, d[use]/weight, weight


def _design(x, bins):
    return np.column_stack((np.repeat(x, bins, axis=0), np.tile(np.arange(bins), len(x))))


def fit_tree_offsets(x_fit, fit_blocks, time, cause, x_eval, eval_blocks, knots, *, seed):
    if (fit_blocks.ndim != 4 or fit_blocks.shape[1] != 4 or eval_blocks.shape[1:] != fit_blocks.shape[1:]
            or fit_blocks.shape[-1] != 2 or len(x_fit) != len(time) or len(fit_blocks) != len(x_fit)
            or len(eval_blocks) != len(x_eval)):
        raise ValueError('Poisson screen expects four aligned additive spline blocks and two causes')
    known = cause >= 0
    stop = np.ceil(np.minimum(time[known], knots[-1]+1)).astype(int)
    observed = cause[known]
    event = (observed > 0) & (stop <= knots[-1])
    if set(observed[event]) != {1, 2}:
        return None
    bins = fit_blocks.shape[-2]
    exposure = day_exposure(knots, stop+event)
    event_bins = np.searchsorted(knots[1:-1], stop[event], side='right')
    event_matrix = np.zeros((len(stop), bins, 2))
    event_matrix[np.flatnonzero(event), event_bins, observed[event]-1] = 1.
    fixed = fit_blocks[known, 0] + fit_blocks[known, 1] + fit_blocks[known, 3]
    x0, x1 = _design(x_fit[known], bins), _design(x_eval, bins)
    log_tree = np.empty_like(eval_blocks[:, 2], dtype=float)
    for c in range(2):
        use, target, w = exposure_target(exposure, fixed[..., c], event_matrix[..., c])
        fit_x = x0[use.ravel()]
        keep = np.isfinite(fit_x[w > 0]).any(0)
        tree = HistGradientBoostingRegressor(loss='poisson', max_iter=24, max_leaf_nodes=8,
                                             learning_rate=.08, min_samples_leaf=20,
                                             l2_regularization=.1, early_stopping=False, random_state=seed)
        mean = tree.fit(fit_x[:, keep], target, sample_weight=w).predict(x1[:, keep])
        if not np.isfinite(mean).all() or (mean <= 0.).any():
            raise ArithmeticError('invalid Poisson relative-rate prediction')
        log_tree[..., c] = np.clip(np.log(mean), -8., 8.).reshape(len(x_eval), bins)
    return log_tree-eval_blocks[:, 2]


def screen_grid(wide, tree_delta, neural_delta, time, cause, horizons, knots, km, *, censor_floor):
    from .registry import _multiclass_scores
    from .training import horizon_categories

    known = cause >= 0
    if not known.any():
        return {'status': 'blocked', 'reason': 'no inner validation outcomes', 'promotion': False}
    support = {int(h): horizon_categories(time[known], cause[known], h, km)
               for h in horizons if km.at(h) >= censor_floor}
    if not support:
        return {'status': 'blocked', 'reason': 'no supported validation horizon', 'promotion': False}
    if neural_delta.shape[0] != len(wide) or neural_delta.shape[2:] != wide.shape[1:]:
        raise ValueError('diagnostic member log rates are not aligned')
    results = []
    for u in GRID if tree_delta is not None else (0.,):
        for alpha in GRID:
            z = wide[known, None] + alpha*neural_delta[known]
            if tree_delta is not None and u != 0.:
                z = z + u*tree_delta[known, None]
            s, f = daily_cif(rates_to_daily(np.exp(z)), knots, list(support))
            state = np.concatenate((s[..., None], f), axis=-1).mean(1)
            results.append({'u': u, 'alpha': alpha, 'horizons': {
                str(h): dict(zip(('log_loss', 'brier'), _multiclass_scores(state[:, j], y, w).mean(0).tolist()))
                for j, (h, (y, w)) in enumerate(support.items())}})
    lowest = min(results, key=lambda r: r['horizons'][str(next(iter(support)))]['log_loss'])
    return {'status': 'measured', 'promotion': False, 'selection_source': 'inner validation only; no outer refit',
            'tree_status': 'measured' if tree_delta is not None else 'blocked; u=0 (missing proper cause support)',
            'grid': results, 'lowest_inner_log_loss': {'u': lowest['u'], 'alpha': lowest['alpha']}}
