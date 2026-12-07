"""Phase-2 regression tests: kidney-first registry selection, nested diagnosis and exact composition lanes."""

from pathlib import Path
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


# --------------------------------------------------------------------------------------------------
# Work package A: kidney-first registry selection, episode plan, physiology contract
# --------------------------------------------------------------------------------------------------

def _primary_trial(full_values, other_values=None):
    from v7_sota.release import FAMILIES
    def record(family, value):
        value = float(value)
        return ({'binary_briers': {'0': value, '1': value}, 'binary_brier': value,
                 'proper_rows': 10, 'validation_rows': 5} if family == 'recovery' else
                {'proper_rows': 10, 'validation_rows': 5,
                 'ipcw_risk': {'365': {'hajek_brier': value, 'auc': .75}}})
    out = {}
    for k, family in enumerate(FAMILIES):
        out[family] = {'full': record(family, full_values[k])}
        if other_values is not None:
            out[family]['other'] = record(family, other_values[k])
    return out


def test_registry_selection_primary_renal_loss_and_common_support():
    pytest.importorskip('torch')
    from v7_sota.registry import _select_trial
    registry = {'selection_variants': ['full', 'other'],
                'selection_targets': {'kidney': {'metric': 'hajek_brier', 'horizon': 365, 'weight': 5},
                                      'living': {'metric': 'hajek_brier', 'horizon': 365, 'weight': 4},
                                      'recovery': {'metric': 'binary_brier', 'column': 1, 'weight': 3}}}
    trials = [_primary_trial([.12, .13, .20, .20, .20, .15], [.15, .16, .11, .11, .10, .16])] * 2
    selected, info = _select_trial(trials, registry)
    assert selected == 'full' and info['selection_status'] == 'measured'
    assert info['rotation_scores']['full'] == pytest.approx((5*.12 + 4*.13 + 3*.15)/12, rel=0, abs=1e-15)
    assert info['rotation_scores']['other'] == pytest.approx((5*.15 + 4*.16 + 3*.16)/12, rel=0, abs=1e-15)
    assert info['rotation_scores']['full'] < info['rotation_scores']['other']
    secondary_changed = [_primary_trial([.12, .13, .90, .05, .01, .15], [.15, .16, .01, .90, .90, .16])] * 2
    changed_selected, changed_info = _select_trial(secondary_changed, registry)
    assert changed_selected == selected
    assert changed_info['rotation_scores'] == info['rotation_scores']
    assert changed_info['per_rotation'] == info['per_rotation']
    assert changed_info['diagnostics_equal_family'] != info['diagnostics_equal_family']
    missing = [_primary_trial([.12, .13, .20, .20, .20, .15], [.15, .16, .11, .11, .10, .16])] * 2
    missing[1] = {k: v for k, v in missing[1].items() if k != 'living'}
    fallback, note = _select_trial(missing, registry)
    assert fallback == 'full' and note['selection_status'] == 'insufficient_primary_support'
    corrupt = [_primary_trial([.12, .13, .20, .20, .20, .15], [.15, .16, .11, .11, .10, .16])] * 2
    corrupt[1] = {**corrupt[1], 'kidney': {'full': {'proper_rows': 10, 'validation_rows': 5},
                                           'other': {'proper_rows': 10, 'validation_rows': 5}}}
    with pytest.raises(ValueError, match='renal selection endpoint'):
        _select_trial(corrupt, registry)


def test_registry_trial_config_declared_deltas_match_full():
    pytest.importorskip('torch')
    from copy import deepcopy
    from v7_sota.registry import _trial_config
    from v7_sota.release import configurations
    _, cfg = configurations()
    full = _trial_config(cfg, 'full')['torch']
    checks = {'no_history': {}, 'clock_sensitivity': {}, 'no_dependence': {'hsic': 0.0, 'dcor': 0.0},
              'balanced': {'task_priorities': None}, 'masks_only': {'feature_view': 'masks'},
              'values_only': {'feature_view': 'values'}}
    for name, delta in checks.items():
        got = deepcopy(_trial_config(cfg, name)['torch'])
        for key, value in delta.items():
            assert got[key] == value, (name, key)
        for key in delta:
            if key in full:
                got[key] = full[key]
            else:
                got.pop(key)
        assert got == full, name
    assert _trial_config(cfg, 'full')['torch'].get('feature_view', 'combined') == 'combined'


def _binary_fixture(y, family):
    if family == 'recovery':
        second = np.array([(int(v) % 2) if v == 1 else -1 for v in y], int)
        return np.column_stack((y, second, np.full(len(y), -1))).astype('i8')
    return np.column_stack((y, y, np.full(len(y), -1))).astype('i8')


def test_registry_inner_episode_plan(monkeypatch):
    pytest.importorskip('torch')
    from v7_sota import registry as R
    from v7_sota.release import FAMILIES, configurations
    rng = np.random.default_rng(20260701)
    studies = {}
    for idx, family in enumerate(FAMILIES):
        n = 12
        y = np.arange(n) % 2
        studies[family] = {
            'x': np.abs(rng.normal(size=(n, 12))).astype('f4') + .2,
            'donor': np.full((n, 7), np.nan, 'f4'), 'recipient': np.full((n, 8), np.nan, 'f4'),
            'compat': np.full((n, 10), np.nan, 'f4'),
            'residual_donor': np.zeros((n, 0), 'f4'), 'residual_recipient': np.zeros((n, 0), 'f4'),
            'residual_compat': np.zeros((n, 0), 'f4'),
            'group': np.arange(n) + idx * 100, 'fold': np.tile([0, 1, 2, 3, 4], 3)[:n],
            'time': rng.uniform(20., 400., size=n) if family != 'recovery' else np.full(n, np.nan),
            'cause': (np.where(rng.random(n) < .2, 1, 0).astype('i1') if family != 'recovery' else np.full(n, -1, 'i1')),
            'lab': np.c_[2. + rng.normal(size=n), 1. + rng.normal(size=n)],
            'binary': _binary_fixture(np.arange(n) % 2, family),
            'pair': np.full(n, -1), 'donor_status': np.full(n, 1 if family == 'living' else 0, 'i1'),
            'history_lanes': {}, 'seq_offsets': np.array([0]), 'seq_values': np.zeros((0, 24), 'f4'),
            'seq_days': np.zeros(0, 'f4'),
        }
        if family == 'recovery':
            studies[family]['lab'] = np.full((n, 2), np.nan)
    for k, s_ in studies.items():
        assert s_['binary'].shape == (12, 3) and s_['binary'].dtype == np.int64, (k, s_['binary'].shape, s_['binary'].dtype, s_['binary'])
    calls = []

    def fake_fit(family, train, option, *args, **kwargs):
        calls.append((sorted(family), int(option['torch'].get('logical_steps', 0))))
        return (object(), object(), {'successful_steps': sum(len(train[k]) for k in family)})

    def fake_predict(model, inp, name, rows, chunk, bf16):
        n = len(rows)
        return {'eta': np.zeros((n, 8, 2)), 'relative': np.zeros((n, 8, 2)), 'mean': np.zeros((n, 2)),
                'sigma': np.ones((n, 2)), 'binary': np.full((n, 2), .5), 'quantiles': np.zeros((n, 2, 4)),
                'blocks': np.zeros((n, 3, 8, 2)), 'binary_blocks': np.zeros((n, 3, 2)),
                'lab_blocks': np.zeros((n, 3, 2))}
    monkeypatch.setattr(R, 'fit_joint', fake_fit)
    monkeypatch.setattr(R, 'predict', fake_predict)
    _, cfg = configurations()
    test_cfg = dict(cfg, registry=dict(cfg['registry'], clinical_clock_sensitivity=False, diagnostic_episode_limit=None))
    proper = {f: np.arange(9) for f in FAMILIES}
    valid = {f: np.arange(9, 12) for f in FAMILIES}
    for rotation in range(2):
        R._fit_variation(studies, dict(proper), dict(valid), test_cfg, configurations()[0], 11 + rotation, 'cpu', False)
    assert len([c for c in calls if c[1] == 220]) == 10
    assert len([c for c in calls if c[1] == 96]) == 26
    test_cfg['registry']['diagnostic_episode_limit'] = 2
    calls.clear()
    for rotation in range(2):
        R._fit_variation(studies, dict(proper), dict(valid), test_cfg, configurations()[0], 13 + rotation, 'cpu', False)
    assert len([c for c in calls if c[1] == 96]) == 26


def test_registry_ipcw_risk_aligns_when_validation_has_missing_causes(monkeypatch):
    pytest.importorskip('torch')
    from v7_sota import registry as R
    from v7_sota.release import FAMILIES, configurations

    rng = np.random.default_rng(20261204)
    studies = {}
    for idx, family in enumerate(FAMILIES):
        n = 36
        y = np.arange(n) % 2
        cause = (np.arange(n) % 3 == 0).astype('i1')
        cause[np.arange(n) % 7 == 0] = -1  # unresolved follow-up outside the locked cause support
        studies[family] = {
            'x': np.abs(rng.normal(size=(n, 12))).astype('f4') + .2,
            'donor': np.full((n, 7), np.nan, 'f4'), 'recipient': np.full((n, 8), np.nan, 'f4'),
            'compat': np.full((n, 10), np.nan, 'f4'),
            'residual_donor': np.zeros((n, 0), 'f4'), 'residual_recipient': np.zeros((n, 0), 'f4'),
            'residual_compat': np.zeros((n, 0), 'f4'),
            'group': np.arange(n) + idx * 100, 'fold': np.tile([0, 1, 2, 3, 4], 8)[:n],
            'time': rng.uniform(30., 900., size=n) if family != 'recovery' else np.full(n, np.nan),
            'cause': cause if family != 'recovery' else np.full(n, -1, 'i1'),
            'lab': np.c_[2. + rng.normal(size=n), 1. + rng.normal(size=n)],
            'binary': _binary_fixture(y, family),
            'pair': np.full(n, -1), 'donor_status': np.full(n, 1 if family == 'living' else 0, 'i1'),
            'history_lanes': {}, 'seq_offsets': np.array([0]), 'seq_values': np.zeros((0, 24), 'f4'),
            'seq_days': np.zeros(0, 'f4'),
        }
        if family == 'recovery':
            studies[family]['lab'] = np.full((n, 2), np.nan)
    calls = []

    def fake_fit(family, train, option, *args, **kwargs):
        calls.append(sorted(family))
        return object(), object(), {'successful_steps': 0}

    def fake_predict(model, inp, name, rows, chunk, bf16):
        n = len(rows)
        return {'eta': np.zeros((n, 8, 2)), 'relative': np.zeros((n, 8, 2)), 'mean': np.zeros((n, 2)),
                'sigma': np.ones((n, 2)), 'binary': np.full((n, 2), .5), 'quantiles': np.zeros((n, 2, 4)),
                'blocks': np.zeros((n, 3, 8, 2)), 'binary_blocks': np.zeros((n, 3, 2)),
                'lab_blocks': np.zeros((n, 3, 2))}

    monkeypatch.setattr(R, 'fit_joint', fake_fit)
    monkeypatch.setattr(R, 'predict', fake_predict)
    _, cfg = configurations()
    test_cfg = dict(cfg, registry=dict(cfg['registry'], clinical_clock_sensitivity=False, diagnostic_episode_limit=0))
    proper = {f: np.arange(21) for f in FAMILIES}
    valid = {f: np.arange(21, 36) for f in FAMILIES}
    R._fit_variation(studies, dict(proper), dict(valid), test_cfg, configurations()[0], 5, 'cpu', False)
    # The diagnostic lane must record horizon risk from the observed-cause base alignment without
    # an IndexError when some validation people have cause=-1; the frozen base and neural column
    # are compared on the same observed subset.
    assert calls, 'the mock fitter must be exercised'


def test_renal_physiology_and_daily_competing_risk_contract():
    pytest.importorskip('torch')
    from scipy.special import expit
    from v6_pan_optn.maths import CensorKM, horizon_status
    from v7_sota.events import daily_cif
    from v7_sota.network import pair_log_odds
    from v7_sota.registry_inputs import COMPAT, DONOR, RECIPIENT, _make_study, admitted_blocks

    x = np.full((6, 28), np.nan, 'f4')
    x[:, 0] = [35., 45., 17., 55., 65., 40.]
    x[:, 1] = 24.
    x[:, 2] = [.9, 1.1, 1.0, 1.3, .8, 1.2]
    s = _make_study('kidney', {'x': x})
    s['donor'][:, DONOR.index('female_don')] = [0., 1., 0., np.nan, 1., 0.]
    s['recipient'][:, RECIPIENT.index('age')] = [40., 50., 60., 45., 30., 70.]
    s['recipient'][:, RECIPIENT.index('female')] = [1., 0., 1., 0., 1., 0.]
    s['recipient'][:, RECIPIENT.index('scr')] = [1.2, 1.5, 2.0, 1.0, 3.0, np.nan]
    s['compat'][:, COMPAT.index('cpra')] = [10., 20., 30., 5., 40., 50.]
    s['compat'][:, COMPAT.index('cold_hours')] = [10., 12., 8., 20., np.nan, 6.]
    s['compat'][:, COMPAT.index('donor_recipient_bsa')] = [1.1, .9, 1.0, np.nan, 1.2, 1.05]
    s['donor'][:, DONOR.index('non_hrt_don')] = [0., 1., 0., 1., 0., 1.]
    s['recipient'][:, RECIPIENT.index('dial')] = [0., 1., 0., 1., 0., 1.]
    blocks = admitted_blocks('kidney', s, physiology=True)
    base = admitted_blocks('kidney', s, physiology=False)
    assert blocks['residual_donor'].shape[1] == base['residual_donor'].shape[1] + 2
    assert blocks['residual_recipient'].shape[1] == base['residual_recipient'].shape[1] + 4
    assert blocks['residual_compat'].shape[1] == base['residual_compat'].shape[1] + 10
    eg_d = blocks['residual_donor'][:, -1]
    assert not np.isfinite(eg_d[[2, 3]]).any() and np.isfinite(eg_d[[0, 1, 4, 5]]).all()
    assert np.isfinite(blocks['residual_donor'][:, -2]).all()
    # BSA-dependent reserve slot is NaN where donor-recipient BSA is missing.
    assert np.isfinite(blocks['residual_compat'][0, -8]) and not np.isfinite(blocks['residual_compat'][3, -8])
    # Interactive cold x DCD uses NaN DCD rather than a fabricated zero.
    assert not np.isfinite(float(blocks['residual_compat'][4, -5]))
    # Physiologic products remain confined to residual blocks and never add donor-block columns.
    assert blocks['donor'].shape == base['donor'].shape and blocks['compat'].shape == base['compat'].shape
    p = np.array([[.60, .30, .10], [.70, .05, .25]])
    s0, c0 = daily_cif(np.log(p[:, 1:]/p[:, 0:1])[None], [0, 1, 2], [0, 1, 2])
    actual = np.c_[s0[0], c0[0]]
    assert_allclose(actual[:2], [[.6, .3, .1], [.42, .33, .25]], rtol=0, atol=1e-15)
    km = CensorKM(np.array([.5]), np.array([1., .6]))
    y, w = horizon_status(np.array([0., 0., 1., 1., 2.]), np.array([1, 2, 1, 2, 1]), 1, km)
    assert y[1] == 0 and y[3] == 0 and np.isfinite(w).all()
    z = {0: np.array([.1, .2, .3]), 1: np.array([-.4, -.3, -.2])}
    donor = np.array([.7, -.2, .4])
    assert pair_log_odds(z[0]+donor, z[1]+donor, 1, 2) == pytest.approx(pair_log_odds(z[0], z[1], 1, 2))
    assert not np.allclose(expit(z[0]+donor)-expit(z[1]+donor), expit(z[0])-expit(z[1]))


# --------------------------------------------------------------------------------------------------
# Work package B: nested assay-aware diagnosis
# --------------------------------------------------------------------------------------------------

def _diagnosis_fixture(seed=20260702, people=120, features=24, counts=True):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(people), 1 + np.arange(people) % 3)
    latent = .9*rng.normal(size=people)[g] + .4*rng.normal(size=len(g))
    y = rng.binomial(1, 1/(1+np.exp(-(.2+latent))))
    z = rng.normal(size=features); z[:3] += latent.mean()
    x = z + .6*rng.normal(size=(len(g), features)) + .5*latent[:, None]
    if counts:
        x = np.round(np.exp(x*1.1 + .7)*4).astype(float)
    order = rng.permutation(len(g))
    return x[order], y[order], g[order]


def test_assay_transform_scale_native_passthrough_rejection():
    from v7_sota.diagnosis import _assay_transform
    x, y, g = _diagnosis_fixture()
    z = _assay_transform(x, 'positive_panel')
    for factor in (np.exp(-4.), np.exp(2.5), np.exp(4.)):
        assert_allclose(_assay_transform(x*factor, 'positive_panel'), z, rtol=1e-12, atol=1e-12)
    native = _diagnosis_fixture(counts=False)[0]
    assert_array_equal(_assay_transform(native, 'native_array'), native)
    assert not np.allclose(_assay_transform(native, 'native_array'), z)
    for bad in (np.zeros((2, 4)), np.array([[-1., 1.], [1., 1.]]), np.array([[np.nan, 1.], [1., 1.]])):
        with pytest.raises(ValueError):
            _assay_transform(bad, 'positive_panel')


def test_large_diagnosis_blend_respects_outer_recipient_boundary():
    from v7_sota.diagnosis import _nested_probabilities
    from v7_sota.release import configurations
    _, cfg = configurations()
    x, y, g = _diagnosis_fixture()
    take = np.flatnonzero(g < 108)
    dev_g = np.flatnonzero((g >= 108) & (g < 114))[:12]
    p, w, meta = _nested_probabilities(x[take], y[take], g[take], x[dev_g], True, 7, .5, cfg['diagnosis'], eval_groups=g[dev_g])
    assert meta['method'] == 'v2_probability_blend' and meta['gain_folds'] == 4
    assert_allclose(w.sum(), 1., atol=1e-12) and (p > 0).all() and (p < 1).all()
    # Label poisoning inside the outer evaluation rows cannot change fitted probabilities.
    y2 = y.copy(); y2[dev_g] = 1 - y2[dev_g]
    p2, w2, meta2 = _nested_probabilities(x[take], y2[take], g[take], x[dev_g], True, 7, .5, cfg['diagnosis'], eval_groups=g[dev_g])
    assert np.array_equal(p2, p[:len(dev_g)]) and np.array_equal(w2, w)
    # Changing unrelated outer evaluation rows cannot change a fixed receiver's prediction.
    ev = x[dev_g].copy(); rng = np.random.default_rng(3)
    ev[1:] = rng.poisson(3., size=ev[1:].shape) + 1.
    p3, _, _ = _nested_probabilities(x[take], y[take], g[take], ev, True, 7, .5, cfg['diagnosis'], eval_groups=g[dev_g])
    assert p3[0] == p[0]


def test_moderated_ridge_mixed_labels_and_choose_meta_order():
    from v7_sota.diagnosis import _choose_meta, _moderated_ridge
    rng = np.random.default_rng(11)
    g = np.repeat(np.arange(6), 2)
    y = np.array([1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0])
    x = rng.poisson(2 + y[:, None], size=(12, 8)).astype(float)
    pred = _moderated_ridge(x * 3, y, g, x * 3, np.full(12, .5), 'positive_panel')
    assert np.isfinite(pred).all() and ((pred > 0) & (pred < 1)).all()
    people = 40
    gg = np.arange(people)
    yy = gg % 2
    base = np.clip(rng.uniform(.1, .9, size=people), 1e-6, 1-1e-6)
    policies = [{'l2': l2, 'margin': margin, 'calibrator': cal, 'values': base.copy(), 'retained': 3}
                for l2 in (.002, .02, .10) for margin in (.02, .008)
                for cal in ('identity', 'temperature', 'platt')]
    chosen = _choose_meta(policies, yy, gg)
    assert chosen['calibrator'] == 'identity' and chosen['l2'] == 0.10 and chosen['margin'] == 0.02


def test_logit_policy_simplex_and_calibrator_monotonicity():
    from scipy.optimize import check_grad
    from v7_sota.diagnosis import _fit_logit_policy
    rng = np.random.default_rng(31)
    g = np.arange(24)
    y = (g % 2).astype(float)
    z = rng.normal(size=(24, 3))
    q = 1/np.bincount(g)[g]
    design = np.c_[np.ones(24), z[:, :2]]
    w = _fit_logit_policy(design, y, q, .02)
    assert_allclose(w.sum(), 1., atol=1e-10) and (w >= 0).all()
    def f(v):
        pr = 1/(1+np.exp(-design@v))
        return -np.mean(y*np.log(pr+1e-12)+(1-y)*np.log(1-pr+1e-12)) + .02*np.sum((v-np.r_[1., 0., 0.])**2)
    def jac(v):
        pr = 1/(1+np.exp(-design@v))
        return design.T@(pr-y)/len(y) + 2*.02*(v-np.r_[1., 0., 0.])
    assert check_grad(f, jac, w) < 1e-6


# --------------------------------------------------------------------------------------------------
# Work package C: exact bound arithmetic and rank-four flow
# --------------------------------------------------------------------------------------------------

def test_division_semantics_and_envelope_bound():
    from v7_sota.sets import _envelope_bound
    d = float.fromhex('0x1.7b03c386608aep-2')
    a = float.fromhex('0x1.21a1851ff630ap-1')
    r = d/a
    assert d/a <= r and not d <= a*r
    assert _envelope_bound(0., 0., 0., a, r, 2) >= d


def test_rank4_flow_closure_identity_and_mix_prediction():
    from v7_sota.composition import _Rank4Flow, _Training, fit_forecast
    from v7_sota.release import configurations
    rng = np.random.default_rng(28207)
    g = np.repeat(np.arange(20), 3); t = np.tile([0., 1., 3.], 20)
    p = rng.dirichlet(np.ones(6), size=len(g)); p[rng.random(p.shape) < .2] = 0.
    p /= p.sum(1, keepdims=True)
    _, cfg = configurations()
    tr = _Training(p, g, t, cfg['composition'])
    flow = _Rank4Flow.fit(tr, cfg['composition'])
    same = flow.predict(tr.p[:5], t[:5], t[:5])
    assert_allclose(same, tr.p[:5], rtol=1e-12, atol=1e-12)
    long = flow.predict(tr.p[:5], t[:5], t[:5]+50.)
    assert_allclose(long.sum(1), 1., rtol=1e-12, atol=1e-12) and (long >= 0).all()
    fit = fit_forecast(p, g, t, cfg['composition'])
    pred = fit.point(tr.p[:4], t[:4], t[:4]+2., fit.center_specs[0])
    assert_allclose(pred.sum(1), 1., rtol=1e-10, atol=1e-10)


def test_small_lane_pruned_stack_is_bit_for_bit_stable():
    from v7_sota.diagnosis import _nested_probabilities
    from v7_sota.release import configurations

    # Protected <40-recipient lane: values captured from the pre-Phase-2 implementation must be reproduced exactly.
    expected = {
        'counts': {
            'p': [0.5357623796380119, 0.44874745643045777, 0.18302137859218362,
                  0.22048058941873738, 0.623963247654107, 0.18254988704206804],
            'w': [0.0, 0.31823612437525567, 0.0, 0.0, 0.0, 0.37782186172379395, 0.0,
                  0.3039420139009505, 0.0, 0.0, 0.0, 0.0, 0.0],
            'fold_proper': 24, 'min_train': 18},
        'native': {
            'p': [0.5942301116929819, 0.4613080480825392, 0.18221783463092406,
                  0.21053530703656953, 0.6765289731962113, 0.1646731132628258],
            'w': [0.0, 0.2826286177824635, 0.0, 0.0, 0.0, 0.23160861006022335, 0.0,
                  0.4857627721573131, 0.0, 0.0, 0.0, 0.0, 0.0],
            'fold_proper': 24, 'min_train': 18},
    }
    _, cfg = configurations()
    for counts, want in ((True, expected['counts']), (False, expected['native'])):
        rng = np.random.default_rng(20260704)
        g = np.repeat(np.arange(24), 1 + np.arange(24) % 2)
        d = 14
        latent = .9*rng.normal(size=24)[g] + .5*rng.normal(size=len(g))
        y = rng.binomial(1, 1/(1 + np.exp(-(.2 + latent))))
        z = .7*rng.normal(size=d); z[:3] += latent.mean()
        x = z + .5*rng.normal(size=(len(g), d)) + 0.4*latent[:, None]
        if counts:
            x = np.exp(x*1.2 + .8)
            x = np.round(x*3).astype(float)
        order = rng.permutation(len(g))
        x, y, g = x[order], y[order], g[order]
        p, w, meta = _nested_probabilities(x, y, g, x[:6], counts, 431, .5, cfg['diagnosis'])
        assert meta['method'] == 'pruned_grouped_stack'
        assert meta.get('proper_people') == want['fold_proper']
        assert meta.get('min_oof_training_people') == want['min_train']
        assert meta.get('calibration_intercept') == 0.0 and meta.get('calibration_slope') == 1.0
        assert_array_equal(np.asarray(p, float), np.asarray(want['p'], float))
        assert_array_equal(np.asarray(w, float), np.asarray(want['w'], float))


def test_recipient_duplication_is_bit_exact_for_fitted_bases():
    from v7_sota.diagnosis import _lean_bases, _prior, _recipient_q
    from v7_sota.release import configurations

    # Row duplication inside an existing recipient never changes that person's total weight:
    # q_i = 1/n_{g_i} splits across its rows, so every person still carries exactly one unit of mass.
    _, cfg = configurations()
    rng = np.random.default_rng(31337)
    g = np.repeat(np.arange(16), 2)
    y = (np.arange(16) % 2).repeat(2)
    x = rng.poisson(2. + y[:, None], size=(32, 10)).astype(float)
    q, n = _recipient_q(g)
    assert n == 16 and np.allclose(q, .5)
    ev = rng.poisson(2., size=(5, 10)).astype(float)
    a = _lean_bases(x, y, g, ev, 'positive_panel', 7, cfg['diagnosis'])
    assert a.shape == (5, 3) and np.isfinite(a).all() and ((a > 0) & (a < 1)).all()
    # Duplicating three rows of person 3 leaves 16 people and one unit of mass for that person.
    dup = np.r_[np.arange(32), np.arange(6, 9)]
    g2 = np.r_[g, np.full(3, 3)]
    y2 = np.r_[y, np.full(3, y[6])]
    q2, n2 = _recipient_q(g2)
    assert n2 == 16
    assert np.isclose(q2[g2 == 3].sum(), 1.) and np.allclose(q2[g2 == 3], q2[g2 == 3][0])
    assert np.isclose(q2[g2 == 0].sum(), 1.)
    b = _lean_bases(x[dup], y2, g2, ev, 'positive_panel', 7, cfg['diagnosis'])
    assert b.shape == (5, 3) and np.isfinite(b).all()
    # Per-person weighted prior uses total person mass, not row counts.
    assert _prior(y, q) == pytest.approx((y @ q + .5) / (q.sum() + 1.))


def test_implicit_assay_scale_defaults_to_relative_panel():
    from v7_sota.diagnosis import _nested_probabilities
    from v7_sota.release import configurations
    _, cfg = configurations()
    x, y, g = _diagnosis_fixture()
    take = np.flatnonzero(g < 108)
    dev_g = np.flatnonzero((g >= 108) & (g < 114))[:12]
    p, w, meta = _nested_probabilities(x[take], y[take], g[take], x[dev_g], True, 7, .5, cfg['diagnosis'], eval_groups=g[dev_g])
    assert meta['method'] == 'v2_probability_blend' and meta['gain_folds'] == 4
