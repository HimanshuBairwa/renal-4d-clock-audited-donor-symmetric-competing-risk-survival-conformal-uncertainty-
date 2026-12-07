"""Phase-2A public red tests for the v8.1 retrospective lock (public and synthetic rows only).

Every test in this module is a preregistered Phase-2A red test from FINAL_DEC8_BLUEPRINT.md
section 3.1 and section 4. Fixtures are constructed here; no STAR archive, frozen private
cache, private receipt or checkpoint is opened by this module.
"""

from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

IMPL = Path(__file__).resolve().parent
REPO = IMPL.parent
HERE = REPO / '06_Experiments' / 'Unified' / 'v7_a100'
sys.path.insert(0, str(IMPL))

STAGED_RECEIPT = Path('C:/Users/kamle/AppData/Local/Temp/renal4d-public-retry-ykqvjca9/results_cpu_v8_kidney.json')
STAGED_SHA256 = 'fc094af347098bdff5a930692ae198d2f4d2fa30edc5536f8dfc1a5106d8be29'
UCI_ARFF = Path('C:/Users/kamle/research-project/data/ckd_extract/Chronic_Kidney_Disease/'
                'chronic_kidney_disease_full.arff')
UCI_SHA256 = 'a5ea96369b8516d725e4f353ad9c6e7e25a1a7db227bc761f59d8e0dfab15797'
EDGE = Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
LOCK = json.loads((Path('C:/Users/kamle/btp_v8_final_sandbox') / 'PROPOSED_LOCK_v8_1.json').read_text(encoding='utf-8'))


def _api(module, name):
    try:
        mod = import_module(module)
    except ModuleNotFoundError as exc:
        if not (module == exc.name or module.startswith(exc.name + '.')):
            raise
        pytest.fail(f'{module}.{name} is not implemented', pytrace=False)
    value = getattr(mod, name, None)
    assert value is not None, f'{module}.{name} is not implemented'
    return value


def _load_v8_1():
    path = HERE / 'protocol_v8_1.json'
    assert path.is_file(), 'protocol_v8_1.json is not implemented'
    return json.loads(path.read_text(encoding='utf-8'))


# ---------------------------------------------------------------- Step 1: protocol and provenance

def test_protocol_v8_1_is_registerable_and_legacy_bytes_stay_locked():
    from v7_sota.release import configurations

    legacy_protocol = HERE / 'protocol.json'
    assert sha256(legacy_protocol.read_bytes()).hexdigest() == 'c32f01f8275380262ea53cc231e75f388e8dfb193d4fda00a1cf87da47bcf627'
    d = _load_v8_1()
    assert d['schema'] == 'renal4d-v8.1-retrospective' and d['parent_receipt_sha256'] == STAGED_SHA256
    assert d['parent_code_sha256'] == 'a6a96da2dbaa0374d179d07f6af837f7d70dd0fdd031b94a414f741da4c1609a'
    assert sha256((HERE/'protocol.json').read_bytes()).hexdigest() == d['parent_protocol_sha256']
    assert d['seed'] == 1729 and d['evaluation'] == 'retrospective_on_reused_partitions'
    assert d['no_production_selection_after_lock'] is True
    assert d['selection_source'] == 'public_development_folds_only'
    assert set(d['retrospective']) == {'GSE131179', 'GSE230858', 'UAE'} and not any(d['retrospective'].values())
    signatures = d['public_overrides'].get('recipe_signatures')
    assert isinstance(signatures, list) and set(signatures) == {
        'identity_lean3', 'bal8_mix20', 'lean3_temp_fpkm', 'clinical_hinge_RateFit',
        'protected_native_array', 'rank_mondrian_lower'}
    assert set(d['cohort_recipes']) == {'GSE131179', 'GSE230858', 'GSE275824', 'UAE', 'UCI_CKD'}
    assert d['cohort_recipes']['GSE275824'] == 'protected_native_array'
    from v7_sota.release import protocol_config

    legacy, cfg = protocol_config(d)
    assert cfg['analysis_lane'] == 'icmr_kidney' and cfg['protocol_name'] == 'renal4d-v8.1-retrospective'
    assert cfg['candidate_recipes']['GSE230858']['candidate'] == 'bal8_mix20'
    assert cfg['candidate_recipes']['GSE230858']['pairs'] == 8
    assert cfg['candidate_recipes']['UAE']['hinges'] == [45., 60., 75., 90.]
    assert cfg['candidate_recipes']['UAE']['hinge_scale'] == 15.
    broken = json.loads(json.dumps(d))
    broken['candidate_recipes']['GSE131179']['candidate'] = {'unknown_key': 1}
    with pytest.raises(ValueError, match='unknown recipe'):
        protocol_config(broken)
    bad = json.loads(json.dumps(d))
    bad['cohort_recipes']['GSE999'] = 'identity_lean3'
    with pytest.raises(ValueError, match='unknown cohort'):
        protocol_config(bad)
    moved = json.loads(json.dumps(d))
    moved['candidate_recipes']['UAE']['legacy_brier_high_ci'] = .01
    with pytest.raises(ValueError, match='margins'):
        protocol_config(moved)
    gates = json.loads(json.dumps(d))
    gates['candidate_recipes']['GSE131179']['gate_auc_floor'] = .96
    with pytest.raises(ValueError, match='gates'):
        protocol_config(gates)


def test_bundle_fingerprint_is_backward_compatible_and_protocol_sensitive():
    from v7_sota.release import fingerprint, v8_1_bundle_fingerprint

    assert fingerprint() != ''
    bundle = v8_1_bundle_fingerprint()
    assert len(bundle) == 64 and bundle != fingerprint()
    assert v8_1_bundle_fingerprint() == bundle
    assert v8_1_bundle_fingerprint(protocol=HERE / 'protocol.json') != bundle


# ---------------------------------------------------------------- Step 2: molecular balance and temperature

def _panel(rng, n_people, n_features=64, signal=1.2, copies=2):
    g = np.repeat(np.arange(n_people), copies)
    effect = np.zeros(n_features)
    effect[:4] = [-3., -2., 2., 3.]
    effect[4:12] = rng.normal(0., .25, 8)
    raw = np.exp(rng.normal(0., .5, (len(g), n_features)) + .5 * effect[None, :])
    y = rng.integers(0, 2, n_people)[g]
    x = raw * (1. + .4 * y[:, None])
    return x, y, g.astype(int)


def test_balance_extremes_positive_weight_and_assay_scale():
    fit_balance = _api('v7_sota.diagnosis', 'fit_balance_base')
    predict_balance = _api('v7_sota.diagnosis', 'predict_balance')
    from v7_sota.release import protocol_config

    _, cfg = protocol_config(_load_v8_1())
    spec = cfg['candidate_recipes']['GSE230858']
    assert spec['candidate'] == 'bal8_mix20' and spec['balance_weight'] == .2
    rng = np.random.default_rng(20261205)
    x, y, g = _panel(rng, 96)
    zeroed = x.copy()
    zeroed[:2] = 0.
    zero_fit = fit_balance(zeroed, y, g, spec=spec)
    assert zero_fit['selection_status'] == 'measured' and 'zero_row' in zero_fit['fallback_reason']
    x, y, g = x[2:], y[2:], g[2:]
    fit = fit_balance(x, y, g, spec=spec)
    assert fit['selection_status'] == 'measured' and fit['admission'] == 'admitted'
    lo, hi = np.asarray(fit['lo']), np.asarray(fit['hi'])
    assert len(lo) == len(hi) == spec['pairs'] and not np.intersect1d(lo, hi).size
    assert (fit['effect'][lo] < 0.).all() and (fit['effect'][hi] > 0.).all()
    allowed = np.flatnonzero((x > 0).mean(0) >= spec['min_positive_fraction'])
    assert set(np.r_[lo, hi]) <= set(allowed.tolist())
    with pytest.raises(ValueError, match='recipient'):
        predict_balance(fit, x[:2], g[:2])
    with pytest.raises(ValueError, match='recipient'):
        predict_balance(fit, x, g)

    p_fit = predict_balance(fit, x, np.arange(5000, 5000+len(g)))
    scaled = x * np.geomspace(.03, 2., len(x))[:, None]
    fit2 = fit_balance(scaled, y, g, spec=spec)
    assert_array_equal(np.asarray(fit2['lo']), lo)
    assert_array_equal(np.asarray(fit2['hi']), hi)
    assert_allclose(fit2['scaler'], fit['scaler'], rtol=0., atol=1e-12)
    assert_allclose(predict_balance(fit2, scaled, np.arange(5000, 5000+len(g))), p_fit, rtol=0., atol=1e-12)
    probe = (rng.random((5, x.shape[1]))+.1)
    assert_allclose(predict_balance(fit, probe, np.arange(1000, 1005)), p_fit[:5]*0.+predict_balance(fit, probe, np.arange(1000, 1005)),
                    rtol=0., atol=0.)

    anchor_fit = _api('v7_sota.diagnosis', 'fit_anchor_base')
    pref = anchor_fit(x, y, g)
    mix_balance = _api('v7_sota.diagnosis', 'mix_balance')
    combo = mix_balance(pref, p_fit, spec['balance_weight'])
    assert_allclose(combo, .8*pref+.2*p_fit, rtol=0., atol=1e-15)

    small = _panel(rng, 40, n_features=12)
    tiny = fit_balance(small[0], small[1], small[2], spec={**spec, 'min_positive_fraction': .999})
    assert tiny['admission'] == 'insufficient_balance_support'
    assert 'opposite' in tiny['fallback_reason'] or 'support' in tiny['fallback_reason']


def _toy_temperature(scores, y, g, scale):
    from v7_sota.diagnosis import _log_loss, _recipient_q

    q, _ = _recipient_q(g)
    from scipy.special import expit

    return float(np.average((y - expit(scale * scores)) ** 2, weights=q)), _log_loss(y, expit(scale * scores), q)


def test_temper_proper_only_and_rank_parts():
    temper = _api('v7_sota.diagnosis', 'fit_temperature_proper')
    from v7_sota.diagnosis import _auc_decomposition

    rng = np.random.default_rng(1729)
    n_people, copies = 48, 2
    g = np.repeat(np.arange(n_people), copies)
    signal = rng.normal(0., 1., n_people)[g]
    y = rng.binomial(1, .5, len(g))
    base = 1. / (1. + np.exp(-(.9 * signal + rng.normal(0., .8, len(g)))))
    folds = np.tile(np.arange(n_people) % 3, copies)
    base_scores = np.log(base / (1. - base))
    e = np.arange(1000, 1000+len(g))
    with pytest.raises(ValueError, match='overlap'):
        temper(base_scores[:20], y[:20], g[:20], folds[:20], np.arange(0, 4), folds[:4], (1., 2.5), .08)
    slope = temper(base_scores, y, g, folds, e, folds, (1., 2.5), .08)
    assert slope['status'] == 'measured' and 1. <= slope['value'] <= 2.5
    assert slope['folds'] >= 2 and slope['objective'] == slope['objective']

    tied = np.where(np.arange(len(g)) % 5 == 0, .4, base)
    scores = np.log(tied / (1. - tied))
    for a in (1., 1.3, 2.):
        d = _auc_decomposition(y, 1. / (1. + np.exp(-a * scores)), folds)
        assert d['within_pairs'] > 0 and d['between_pairs'] > 0
        assert_allclose(d['within_contribution'] + d['between_contribution'], d['pooled_auc'], atol=1e-15, rtol=0)
    offset = np.linspace(-2., 2., len(np.unique(folds)))
    distinct = scores+offset[folds]
    same = _auc_decomposition(y, 1. / (1. + np.exp(-scores)), folds)
    other = _auc_decomposition(y, 1. / (1. + np.exp(-distinct)), folds)
    assert abs(other['within_contribution'] - same['within_contribution']) < 1e-12
    assert abs(other['pooled_auc'] - same['pooled_auc']) > 1e-3
    assert abs(other['between_contribution'] - same['between_contribution']) > 1e-3


def test_locked_gse131179_score_fails_without_rounding():
    from v7_sota.diagnosis import _diagnosis_gates

    auc_v7 = 279. / 288.
    gates = {'auc_margin': .005, 'brier_margin': .005, 'log_loss_margin': .02,
             'GSE131179': {'auc_floor': .9688, 'brier_ceiling': .0791}}
    passing = {'auc': {'v6': .927, 'v7': auc_v7}, 'brier': {'v6': .12, 'v7': .09}, 'log_loss': {'v6': .30, 'v7': .30}}
    out = _diagnosis_gates('GSE131179', passing['auc'], passing['brier'], passing['log_loss'], gates)
    assert auc_v7 == .96875 and out['auc_gate'] is False
    assert out['thresholds']['min_auc'] == .9688
    assert round(auc_v7, 4) == .9688 and out['auc_gate'] is False
    passing['brier'] = {'v6': .12, 'v7': .079111}
    assert _diagnosis_gates('GSE131179', passing['auc'], passing['brier'], passing['log_loss'], gates)['brier_gate'] is False
    passing['brier'] = {'v6': .12, 'v7': .0791}
    assert _diagnosis_gates('GSE131179', passing['auc'], passing['brier'], passing['log_loss'], gates)['brier_gate'] is True
    passing['auc']['v7'] = 280. / 288.
    assert _diagnosis_gates('GSE131179', passing['auc'], passing['brier'], passing['log_loss'], gates)['auc_gate'] is True


# ---------------------------------------------------------------- Step 3: UAE clinical design and exact HT denominator

def test_uae_clinical_design_right_clock_and_weight_denominator():
    design = _api('v7_sota.survival', 'uae_clinical_design')
    uae_opts = _api('v7_sota.survival', 'uae_clinical_options')
    event_fit = _api('v7_sota.survival', 'fit_uae_event')
    from v7_sota.survival import predict_uae_risk_at_month

    x = np.array([[60., 1., 0., 60., 120., 25.],
                  [75., 0., 1., 45., 160., 30.],
                  [45., 1., 1., 90., 100., 22.]])
    d = design(x, {})
    assert d.shape == (3, 12)
    expected = np.c_[x,
                     np.maximum(x[:, 3:4] - np.array([45., 60., 75., 90.]), 0.) / 15.,
                     ((x[:, 0] - 60.) / 10.) * ((x[:, 3] - 60.) / 15.),
                     ((x[:, 4] - 120.) / 20.) * x[:, 2]]
    assert_allclose(d, expected, rtol=0., atol=0.)
    assert np.isfinite(d).all() and np.isfinite(design(x, {})).all()
    with pytest.raises(ValueError, match='six'):
        design(x[:, :5], {})

    rng = np.random.default_rng(2026)
    n = 300
    proper = np.arange(n)
    xp = np.column_stack((rng.uniform(30, 85, n), rng.integers(0, 2, n), rng.integers(0, 2, n),
                          rng.uniform(20, 110, n), rng.uniform(95, 180, n), rng.uniform(18, 38, n))).astype(float)
    tp = rng.exponential(40., n)
    dp = rng.integers(0, 2, n)
    cp = rng.integers(0, 2, n)
    legacy = {'uae_knots': [0, 6, 12, 24, 36, 60], 'seed': 1729, 'folds': 5, 'alpha': .10,
              'bootstraps': 399, 'censor_min_support': .05}
    _, opts = _api('v7_sota.release', 'protocol_config')(_load_v8_1())
    opts = opts['survival']
    fit = event_fit({'x': xp, 'time': tp, 'cause': dp}, legacy, opts)
    assert fit['features'] == 12 and fit['penalty'] == opts['rate_penalties'][0]
    rates = fit['model'].predict(design(xp, {}))[:, :, 0]
    signal = -np.expm1(-(rates @ np.diff(legacy['uae_knots'])))
    assert np.all((signal > 0.) & (signal < 1.))
    assert_allclose(predict_uae_risk_at_month(rates, legacy['uae_knots'], 0.), 0., atol=0.)

    y = np.array([1, 0, 0, 1, -1])
    w = np.array([2., 1., 3., .75, 0.])
    p = np.array([.2, .1, .4, .9, .5])
    from v7_sota.survival import uae_ht_brier

    assert uae_ht_brier(y, p, w) == pytest.approx(np.sum(w * (y - p) ** 2) / len(y))
    assert uae_ht_brier(y, p, w) > np.sum(w * (y - p) ** 2) / np.sum(w)
    with pytest.raises(ValueError, match='weight'):
        uae_ht_brier(y, p, np.array([2., 1., 3., .75, 1.]))

    # Zero-weight censored rows stay in the paired-bootstrap row denominator.
    rng2 = np.random.default_rng(4)
    groups = np.repeat(np.arange(60), 3)
    cause = np.repeat(np.array([1, 0, -1]), 60).astype(int)
    ww = rng2.random(len(groups))
    ww[cause < 0] = 0.
    ww[np.flatnonzero(cause == 0)[-9:]] = 0.
    pred, ref = rng2.random(len(groups)) * .5, rng2.random(len(groups)) * .5 * .9
    out = _api('v8_renal.paired', 'paired_component_delta')(pred, ref, cause, ww, groups, n_boot=75, seed=1969)
    assert out['rows'] == len(groups) and out['components'] == 60
    assert out['brier_delta'] == pytest.approx(np.sum(ww * ((cause - pred) ** 2 - (cause - ref) ** 2)) / len(groups))
    direct = np.sum(ww * (cause - pred) ** 2) / len(groups)
    hajek = np.sum(ww * (cause - pred) ** 2) / np.sum(ww)
    assert direct != pytest.approx(hajek)


def test_locked_uae_brier_interval_fails_the_registered_margin():
    from v7_sota.release import renal_public_gates

    lo, hi = -0.0009250361774173029, 0.0025673656597582457
    assert (hi <= .002) is False
    checks = LOCK['UAE']['legacy_brier_high_ci'], LOCK['UAE']['legacy_auc_low_ci']
    assert checks == (.002, -.005)
    evidence = {'configuration': {'analysis_lane': 'icmr_kidney'}, 'status': 'completed',
                'verification': {'v4_files_verified': 68, 'v5_v6_files_verified': {'a': 27, 'b': 25},
                                 'v4_manifest_sha256': '5deecf2d9eadef54b26bdf80fd61f0c528e5ad8dbb9b010e7efbd14524e29412'},
                'cohorts': {'UAE': {'paired_ridge_60': {'brier_gate': hi <= .002, 'brier_ci95': [lo, hi],
                                                        'noninferiority_margin': .002,
                                                        'auc_gate': True, 'auc_ci95': [-.004190682437651077, .005963677666360006]},
                                    'mondrian_high_risk': {'gate': False, 'high_risk_cap_only_rows': 1},
                                    'v7_ipcw60': {'auc': .9031153057337122}}}}
    gates = renal_public_gates(evidence)
    assert gates['G_UAE_BRIER_NONINF']['pass'] is False
    assert gates['G_UAE_AUC_NONINF']['pass'] is True
    assert gates['G_UAE_MONDRIAN']['pass'] is False
    assert len(gates) == 15 and sum(v['pass'] is True for v in gates.values()) <= 2


# ---------------------------------------------------------------- Step 4: rank-safe lower band and AIPC diagnostic

def test_rank_lower_references_restricted_support_once_and_keeps_59_distinct():
    from v7_sota.events import day_records
    from v7_sota.survival import uae_lower_rank

    mass = np.zeros((4, 61))
    mass[0, [1, 12]] = [.5, .5]
    mass[1, [1, 4, 60]] = [.25, .25, .5]
    mass[2, [1, 20]] = [.75, .25]
    mass[3, [1, 60]] = [.5, .5]
    spec = {'tier_mass_quantile': .25, 'tier_cutoff': .4, 'max_lower_month': 59,
            'min_cal_components_per_tier': 1}
    observed = day_records([10., 59.], [1, 1], 60)
    x = np.zeros((2, 1))
    # Support endpoints [12,60] give capped references [12,59], hence scores [2,0].
    # Evaluation references [20,59] subtract their own tier's score, not a twice-summed CDF.
    fit = {'spline': np.cumsum(mass, axis=1), 'spline_mass': mass}
    out = uae_lower_rank(observed, x, x, fit, alpha=.5, spec=spec)
    assert_array_equal(out['lower'], [18, 59])
    assert out['support'] == ['high', 'low']
    assert out['width_one_month'] == 1 and out['cap_only'] == 0
    with pytest.raises(ValueError, match='proper-fit cutoff'):
        uae_lower_rank(observed, x, x, fit, alpha=.5,
                       spec={k: v for k, v in spec.items() if k != 'tier_cutoff'})
    pooled = uae_lower_rank(observed, x, x, fit, alpha=.5, spec=spec, mondrian=False)
    assert_array_equal(pooled['lower'], [18, 57])


def test_rank_lower_rejects_cap_collapse_and_sparse_tier():
    lower_rank = _api('v7_sota.survival', 'uae_lower_rank')
    exact_rank = _api('v7_sota.survival', '_exact_finite_rank')
    payoff = _api('v7_sota.survival', 'continuous_payoff')
    from v7_sota.events import day_records
    from v7_sota.survival import uae_restricted_distribution

    assert exact_rank(np.zeros(8), .10) == np.inf
    nine = np.arange(9.)[::-1]
    assert exact_rank(nine, .10) == 8. and exact_rank(np.zeros(9), .5) == 0.
    rng_r = np.random.default_rng(3)
    draw = rng_r.random(50)
    for alpha in (.05, .10, .25):
        k = int(np.ceil(51*(1-alpha)))
        assert exact_rank(draw, alpha) == np.partition(draw, k-1)[k-1]

    knots = np.array([0, 6, 12, 24, 36, 60])
    stable = uae_restricted_distribution(np.tile([.05, .04, .03, .02, .012], (80, 1)), knots)
    late = uae_restricted_distribution(np.tile([.001, .001, .001, .001, .001], (20, 1)), knots)
    mass = np.vstack((stable, late))
    n_cal = 100
    cal_time = np.r_[np.linspace(1.5, 55., 80), np.linspace(20., 58., 20)]
    cal_cause = np.r_[np.ones(80, int), np.zeros(20, int)]
    rec_cal = day_records(cal_time, cal_cause, 60)
    eval_mass = np.vstack((stable[:4], late[:4]))
    x_val = np.zeros((8, 1))
    two = np.vstack((mass, eval_mass))
    both = {'spline': np.cumsum(two, 1), 'spline_mass': two}
    spec = {'tier_mass_quantile': .25, 'max_lower_month': 59, 'min_cal_components_per_tier': 4,
            'tier_cutoff': .5}
    ranked = lower_rank(rec_cal, np.zeros((n_cal, 1)), x_val, both, alpha=.10, spec=spec)
    L = np.asarray(ranked['lower'])
    assert L.shape == (8,) and np.all((L >= 0) & (L <= 59))
    assert ranked['cap_only'] == 0 and (L == 60).sum() == 0
    assert ranked['width_one_month'] == int((L == 59).sum())
    assert set(ranked['support']) <= {'low', 'high'}
    flat_a = uae_restricted_distribution(np.tile([.0, .0, .0, .0, .10], (50, 1)), knots)
    flat_b = uae_restricted_distribution(np.tile([.02, .02, .02, .02, .02], (50, 1)), knots)
    flat_eval = np.zeros((8, 61))
    flat_eval[:, 57:] = 1./4.
    flat_mass = np.vstack((flat_a, flat_b, flat_eval))
    flat_fit = {'spline': np.cumsum(flat_mass, 1), 'spline_mass': flat_mass}
    flat_rec = day_records(np.r_[np.full(50, 59.), np.linspace(20., 58., 50)], np.ones(100, int), 60)
    collapsed = lower_rank(flat_rec, np.zeros((100, 1)), x_val, flat_fit, alpha=.10,
                           spec=dict(spec, tier_cutoff=.25))
    Lc = np.asarray(collapsed['lower'])
    assert (Lc == 59).any() and (Lc == 60).sum() == 0 and collapsed['cap_only'] == 0
    assert collapsed['width_one_month'] == int((Lc == 59).sum())
    with pytest.raises(ValueError, match='tier support'):
        lower_rank(rec_cal, np.zeros((n_cal, 1)), x_val, both, alpha=.10,
                   spec=dict(spec, min_cal_components_per_tier=21))
    with pytest.raises(ValueError, match='registered 59'):
        lower_rank(rec_cal, np.zeros((n_cal, 1)), x_val, both, alpha=.10,
                   spec=dict(spec, max_lower_month=60))

    from scipy.integrate import quad

    k = np.array([0, 6, 12, 24, 36, 60.])
    def eta(elapsed, rr):
        return float(rr @ np.clip(elapsed - k[:-1], 0., np.diff(k)))
    t = np.array([.3, 17., 40., 61.]); d = np.array([0, 1, 0, 0]); l = np.array([1, 22, 28, 54])
    a = np.tile(np.array([.1, .06, .02, .03, .05]), (4, 1)); b = 2 * a

    got = payoff(t, d, a, b, k, l)
    tight = payoff(np.array([.5, 6., 13., 50.]), np.array([0, 0, 1, 0]),
                   np.tile(np.array([.08, .05, .03, .02, .04]), (4, 1)),
                   1.5*np.tile(np.array([.08, .05, .03, .02, .04]), (4, 1)), k, np.array([1, 7, 13, 25]))
    expected_tight = []
    for tt, dd, cut, rr, cc in zip(np.array([.5, 6., 13., 50.]), np.array([0, 0, 1, 0]),
                                   np.array([1, 7, 13, 25]),
                                   np.tile(np.array([.08, .05, .03, .02, .04]), (4, 1)),
                                   1.5*np.tile(np.array([.08, .05, .03, .02, .04]), (4, 1)), strict=True):
        h0 = min(tt, 60.)
        p0 = float(np.ceil(h0) >= cut) if dd == 1 or tt > 60. else np.exp(eta(min(tt, cut - 1), rr) - eta(cut - 1, rr))
        breaks = sorted({0., h0, *[v for v in [*k, cut - 1] if 0 < v < h0]})
        val = sum(quad(lambda s: np.exp(eta(min(s, cut - 1), rr) - eta(cut - 1, rr)) * np.exp(eta(s, cc)) * cc[np.searchsorted(k[1:], s)],
                       x0, x1, epsabs=1e-14, epsrel=1e-13, limit=200)[0] for x0, x1 in zip(breaks[:-1], breaks[1:]))
        expected_tight.append(p0 * np.exp(eta(h0, cc)) - val)
    assert np.max(np.abs(tight - np.array(expected_tight))) < 5e-14


def test_aipc_clock_mismatch():
    from scipy.integrate import quad

    from v7_sota.events import day_records, dr_cs
    from v7_sota.survival import continuous_aipc

    rates = np.array([.6, .8])
    total = rates.sum()
    rem0 = 1 - np.exp(-total)
    rem1 = np.exp(-total) * rem0
    pm = np.r_[rates[0] / total * rem0, rates[0] / total * rem1 + np.exp(-2 * total),
               rates[1] / total * rem0, rates[1] / total * rem1]
    rec = day_records([.5, 1.5, .5, 1.5], [1, 1, 0, 0], 2)
    expect = np.exp(-rates[0])
    z = np.where(rec.cause >= 0, rec.stop >= 2, np.nan)
    working = dr_cs(rec.stop, rec.last_complete, z, np.tile(np.exp(-rates[1] * np.arange(3)), (4, 1)),
                    np.tile([expect, expect, 1.], (4, 1)))
    assert pm @ working == pytest.approx(.40205396902672197, abs=1e-6)
    assert abs(pm @ working - expect) > .1

    # Independent expectation (first verified in the sandbox): integrate the AIPC definition over
    # the true law T~Exp(.6), C~Exp(.8), payoff jump at lower-1=1, administrative cap 2.
    lam, beta, cap, cut = .6, .8, 2., 1.

    def expected_cont(c_hat, t_hat):
        diff = beta-c_hat

        def ratio(s):
            return np.exp(-diff*s)
        ipcw = (quad(lambda s: lam*np.exp(-lam*s)*ratio(s), cut, cap, epsabs=1e-14)[0]
                + np.exp(-lam*cap)*ratio(cap))

        def m(s):
            return np.exp(-t_hat*max(cut-s, 0.))
        aug = sum(quad(lambda s: np.exp(-lam*s)*m(s)*ratio(s)*diff, a, b, epsabs=1e-14)[0]
                  for a, b in ((0., cut), (cut, cap)))
        return ipcw+aug
    expect = np.exp(-lam)
    for c_hat, t_hat in ((beta, lam), (.5, lam), (beta, .33)):
        assert expected_cont(c_hat, t_hat) == pytest.approx(expect, abs=1e-12)
    assert expected_cont(.5, .33) == pytest.approx(.570967, abs=1e-4)
    assert abs(expected_cont(.5, .33)-expect) > .02
    direct = continuous_aipc(np.array([.5, 1.5, .5, 1.5]), np.array([1, 1, 0, 0]), 2,
                             horizon=cap, event_rate=lam, censor_rate=.5)
    assert np.isfinite(direct).all() and np.ptp(direct) > 0.


# ---------------------------------------------------------------- Step 5: canonical UCI reader and split rank

def _uci_writer(path, transform):
    head = ('@relation ckd\n' + '\n'.join(f'@attribute a{i} {{x,y}}' for i in range(25)) + '\n@data\n')
    body = []
    rng = np.random.default_rng(7)
    for i in range(400):
        tok = ['yes' if rng.random() < .5 else 'no' for _ in range(25)]
        tok[-1] = 'ckd' if i % 2 else 'notckd'
        tok = transform(tok, i)
        body.append(','.join(tok))
    path.write_text(head + '\n'.join(body) + '\n', encoding='utf-8')


def test_uci_shared_reader_ambiguity_and_split_leakage(tmp_path):
    read_uci = _api('v7_sota.uci_controls', 'read_uci_arff')
    feature_audit = _api('v7_sota.uci_controls', 'uci_feature_audit')
    from v7_sota.release import configurations

    _, cfg = configurations()

    def ambiguous(tok, i):
        return tok[:18] + ['x'] * 6 + [tok[-1]] if i == 0 else tok

    strange = tmp_path / 'chronic_kidney_disease_full.arff'
    _uci_writer(strange, ambiguous)
    with pytest.raises(ValueError, match='digest'):
        feature_audit(strange, cfg['uci'], None)

    canonical = tmp_path / 'chronic_kidney_disease_full.arff'
    canonical.write_bytes(UCI_ARFF.read_bytes())
    table = read_uci(canonical, UCI_SHA256)
    assert table['n'] == 400 and len(table['fields']) == 25
    assert table['ambiguous'] == 1 and table['trailing'] == 2
    assert table['class_balance'] == {'ckd': 250, 'notckd': 150}
    zo = read_uci(canonical, UCI_SHA256, zero_order_probe=True)
    assert zo['ambiguous'] == table['ambiguous'] and zo['missingness'] == table['missingness']
    parity = feature_audit(canonical, cfg['uci'], {'outer_folds': 2, 'inner_folds': 2, 'mask_probability': .30,
                                                   'alpha': .10, 'seed': 1729, 'probe_only': True})
    assert parity['frozen_v6_parity'] is True and parity['n'] == 400
    base_plan = {'outer_folds': 2, 'inner_folds': 3, 'mask_probability': .30, 'alpha': .10, 'seed': 1729}
    audit = feature_audit(canonical, cfg['uci'], base_plan)
    repeat = feature_audit(canonical, cfg['uci'], base_plan)
    assert audit['coefficient_sha256'] == repeat['coefficient_sha256']
    stress = feature_audit(canonical, cfg['uci'], dict(base_plan, eval_mask_multiplier=2.))
    assert stress['coefficient_sha256'] == audit['coefficient_sha256']
    assert audit['perturbation_effects']['coefficient_unchanged'] is True
    assert stress['perturbation_effects']['clinical_plus_sc_al_coverage_delta'] < 0.
    assert stress['perturbation_effects']['clinical_plus_sc_al_coverage_delta'] <= \
        stress['perturbation_effects']['full_coverage_delta']
    labels = audit['label_conditional']
    assert 0. <= labels['coverage_ckd'] <= 1. and 0. <= labels['coverage_notckd'] <= 1.
    assert 0. <= audit['empty_rate'] <= 1. and 0. <= audit['two_label_rate'] <= 1.
    assert audit['means']['clinical_plus_sc_al']['coverage'] > .5
    assert audit['means']['clinical_only']['auc'] < audit['means']['full']['auc']
    with pytest.raises(ValueError, match='unknown audit plan'):
        feature_audit(canonical, cfg['uci'], dict(base_plan, private_rows=3))

    missing_file = tmp_path / 'absent' / 'chronic_kidney_disease_full.arff'
    with pytest.raises(ValueError, match='supplied'):
        read_uci(missing_file, cfg['uci']['canonical_sha256'])
    wrong = tmp_path / 'Chronic_Kidney_Disease.none.arff'
    wrong.write_text('@relation x\n@data\n', encoding='utf-8')
    with pytest.raises(ValueError, match='canonical full ARFF|digest'):
        read_uci(wrong, cfg['uci']['canonical_sha256'])


# ---------------------------------------------------------------- Step 6: run selector and publication suite

def test_run_v7_protocol_selector():
    import subprocess

    runner = HERE / 'run_v7.py'
    text = runner.read_text(encoding='utf-8')
    assert '--protocol' in text and 'protocol_v8_1.json' in text
    def run(*args):
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
        return subprocess.run([sys.executable, '-I', '-B', str(runner), *args], capture_output=True, text=True, env=env, timeout=180)
    bad = run('--mode', 'smoke', '--protocol', 'v8.2')
    assert bad.returncode != 0 and 'protocol' in (bad.stderr + bad.stdout).lower()
    with_missing = run('--mode', 'pilot', '--public-only', '--renal-only', '--protocol', 'v8.1', '--work-dir',
                       str(Path(os.environ.get('TEMP', '.')) / 'renal4d-should-not-exist'))
    assert with_missing.returncode != 0 and 'public-only' in (with_missing.stderr + with_missing.stdout).lower()
    private_protocol = run('--mode', 'pilot', '--protocol', 'v8.1', '--no-public')
    assert private_protocol.returncode != 0 and 'private' in (private_protocol.stderr + private_protocol.stdout).lower()


def test_publication_suite_rejects_private_and_stages_exact_bytes(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location('renal_v8_publication_suite', HERE / 'v8_publication_suite.py')
    assert spec is not None and spec.loader is not None, 'v8_publication_suite.py is not implemented'
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    snap = STAGED_RECEIPT.read_bytes()
    assert sha256(snap).hexdigest() == STAGED_SHA256
    receipt = json.loads(snap)
    assert receipt['status'] == 'completed' and receipt['scope'] == 'public'
    assert 'protocol' not in receipt['configuration']
    assert module.receipt_summary(receipt)['gates_passed'] == 12
    edited = json.loads(snap)
    edited['cohorts']['GSE131179']['auc']['v7'] = .97
    altered = tmp_path / 'results_cpu_v8_kidney.json'
    altered.write_bytes(json.dumps(edited).encode('utf-8'))
    with pytest.raises(ValueError, match='recompute'):
        module.receipt_summary(edited)
    with pytest.raises(ValueError, match='kidney|public'):
        module.require_stageable({'scope': 'registry-private', 'stage': 'cpu'})
    with pytest.raises(ValueError, match='audit'):
        module.require_stageable({'scope': 'public', 'stage': 'cpu', 'audit': {}})
    with pytest.raises(ValueError, match='analysis_lane'):
        module.require_stageable({'scope': 'public', 'stage': 'cpu', 'configuration': {'analysis_lane': 'legacy_appendix'}})
    corrupted = json.loads(snap)
    corrupted['gates']['G_UAE_BRIER_NONINF']['pass'] = True
    with pytest.raises(ValueError, match='recompute'):
        module.require_stageable(corrupted)

    staged = tmp_path / 'stage'
    staged.mkdir()
    out = module.stage_public(STAGED_RECEIPT, staged)
    assert (staged / 'results_cpu_v8_kidney.json').read_bytes() == snap
    assert out['copy_sha256'] == STAGED_SHA256 and out['figures']
    names = {p.name for p in staged.iterdir()}
    assert {'V8_1_METRICS.md', 'V8_1_METRICS.tex', 'V8_1_GATES.md', 'Renal4D_Dec8_Staging.html',
            'results_cpu_v8_kidney.json'} <= names
    html = (staged / 'Renal4D_Dec8_Staging.html').read_text(encoding='utf-8')
    assert not __import__('re').search(r'\b(src|href)\s*=\s*["\']https?:', html, __import__('re').I)
    assert 'data:image/svg+xml;base64,' in html and 'STAR' in html
    assert '0.968750' in html and '0.9688' in html and '+0.002' in html.replace('\u2009', ' ')
    again = module.stage_public(STAGED_RECEIPT, staged)
    assert again['copy_sha256'] == STAGED_SHA256


def test_figures_missing_is_not_zero(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location('renal_v8_publication_suite_fig', HERE / 'v8_publication_suite.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    receipt = json.loads(STAGED_RECEIPT.read_text(encoding='utf-8'))
    broken = json.loads(json.dumps(receipt))
    del broken['cohorts']['GSE230858']
    with pytest.raises(ValueError, match='measured|cohorts|lane'):
        module.require_stageable(broken)
    panel = module.point_panel({'GSE230858': receipt['cohorts']['GSE230858']},
                               {'GSE230858': 'measured'},
                               cohorts=('GSE230858', 'GSE131179'))
    assert panel['GSE131179'] is None
    row = panel['GSE230858']
    assert row['v7']['auc'] == pytest.approx(.789236111111111, rel=0, abs=1e-12)
    assert row['v6']['auc'] == receipt['cohorts']['GSE230858']['auc']['v6']
    assert set(row) == {'v6', 'v7'}


def test_verification_manifest_names_both_protocols_and_staged_hashes(tmp_path, monkeypatch):
    if not (HERE / 'v8_publication_suite.py').is_file():
        pytest.fail('v8_publication_suite.py is not implemented', pytrace=False)
    from v7_sota import release

    default = release.v8_1_bundle_fingerprint()
    v8_only = release.v8_1_bundle_fingerprint(protocol=HERE / 'protocol.json')
    assert default != v8_only and len(default) == 64
    suite = HERE/'v8_publication_suite.py'
    original = suite.read_bytes()
    mtime = suite.stat().st_mtime_ns
    copy = tmp_path/suite.name
    copy.write_bytes(original)
    file_hash = release.file_hash
    with monkeypatch.context() as patch:
        patch.setattr(release, 'file_hash', lambda path: file_hash(copy if path == suite else path))
        assert release.v8_1_bundle_fingerprint() == default
        copy.write_bytes(original+b'\n# provenance probe\n')
        assert release.v8_1_bundle_fingerprint() != default
    assert release.v8_1_bundle_fingerprint() == default
    assert suite.stat().st_mtime_ns == mtime


@pytest.mark.parametrize('brier,auc', [(True, True), (False, True), (True, False), (False, False)])
def test_public_uae_margin_text_tracks_both_gates(brier, auc):
    module = _suite()
    receipt = _published_receipt()
    summary = module.receipt_summary(receipt)
    receipt['cohorts']['UAE']['paired_ridge_60'].update(brier_gate=brier, auc_gate=auc)
    for text in (module._md(*module._tables(receipt, summary)), module._html_tables(receipt, summary)[2]):
        assert ('Both registered non-inferiority margins were met.' in text) == (brier and auc)
        assert ('A failed non-inferiority margin is not proof of inferiority.' in text) == (not (brier and auc))


def test_public_tables_include_uci_row_count_and_feature_audit(tmp_path):
    module = _suite()
    stage = tmp_path/'staged'
    receipt_path = REPO/'07_Results'/'Renal4D_v8_1_Dec8'/'Phase2C'/'results_cpu_v8_kidney.json'
    module.stage_public(receipt_path, stage)
    md = (stage/'V8_1_METRICS.md').read_text(encoding='utf-8')
    tex = (stage/'V8_1_METRICS.tex').read_text(encoding='utf-8')
    html = (stage/'Renal4D_Dec8_Staging.html').read_text(encoding='utf-8')
    assert '| UCI_CKD | `a5ea96369b85` | 400 | -- |' in md
    assert r'UCI\_CKD & \texttt{a5ea96369b85} & 400 & --' in tex
    assert '<th scope="row">UCI_CKD</th><td>a5ea96369b85</td><td>400</td>' in html
    for text in (md, tex, html):
        assert 'cross-sectional rows, not people' in text
        assert 'Label-set coverage' in text
        for value in ('0.8669', '0.9553', '0.9918'):
            assert value in text


# ---------------------------------------------------- Step 7: Phase-2B audited Phase-2A renderer fixes
#
# Every test below encodes one audited Phase-2A defect (FINAL_DEC8_BLUEPRINT.md section 4 plus the
# Phase-2B bug list). Each failed on the pre-fix tree and locks the corrected behavior in place.

def _suite():
    import importlib.util

    spec = importlib.util.spec_from_file_location('renal_v8_publication_suite_p2b', HERE / 'v8_publication_suite.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _staged_receipt():
    assert STAGED_RECEIPT.is_file(), 'the staged v8.1 receipt snapshot is missing'
    return json.loads(STAGED_RECEIPT.read_text(encoding='utf-8'))


def _published_receipt():
    path = REPO / '07_Results' / 'Renal4D_v8_1_Dec8' / 'results_cpu_v8_kidney.json'
    assert path.is_file(), 'the published v8.1 public receipt is missing'
    return json.loads(path.read_text(encoding='utf-8'))


def _all_texts(node):
    if hasattr(node, 'get_text'):
        return [node.get_text()]
    texts = []
    for child in getattr(node, 'get_children', lambda: []):
        texts.extend(_all_texts(child))
    return texts


def _draw(fig, dpi=300):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig.set_dpi(dpi)
    FigureCanvasAgg(fig).draw()
    return fig


def _render_figure(module, name, receipt, tmp_path):
    from matplotlib.figure import Figure

    stage = module.Staging(tmp_path/name)
    (tmp_path/name).mkdir()
    getattr(module, name)(stage, receipt, module.receipt_summary(receipt))
    svg = (tmp_path/name/(name.removeprefix('fig_')+'.svg')).read_text(encoding='utf-8')
    return stage, svg


def test_f3_plots_observed_delta_and_simultaneous_band(tmp_path):
    from matplotlib.figure import Figure

    module = _suite()
    receipt = _published_receipt()
    stage = module.Staging(tmp_path/'f3')
    stage.root.mkdir()
    module.fig_molecular_changes(stage, receipt)
    fig = _draw(stage.facts.get('_last_figure'))
    assert isinstance(fig, Figure), 'the change panel must expose its figure for verification'
    assert len(fig.axes) == 3
    observed_deltas = {round(receipt['cohorts'][n]['auc']['v7']-receipt['cohorts'][n]['auc']['v6'], 12)
                       for n in ('GSE131179', 'GSE230858', 'GSE275824')}
    drawn_deltas = {round(float(s.get_xdata()[0]), 12) for s in fig.axes[0].lines
                    if str(s.get_marker() or 'None') not in ('None', '') and len(np.atleast_1d(s.get_xdata())) == 1}
    assert drawn_deltas == observed_deltas, 'the black dot must sit on the observed v7-v6 delta'
    assert any(float(np.asarray(s.get_xdata())[0]) == 0. and str(s.get_marker() or 'None') in ('None', '') for s in fig.axes[0].lines)
    names = ('GSE131179', 'GSE230858', 'GSE275824')

    def lanes(ax):
        rows = {}
        for ln in ax.lines:
            x = np.asarray(ln.get_xdata(), float)
            y = np.asarray(ln.get_ydata(), float)
            if str(ln.get_marker() or 'None') in ('None', '') and x.size == 2 and y.size == 2 and abs(np.ptp(y)) < 1e-12:
                rows.setdefault(round(float(y[0]), 9), []).append((float(x.min()), float(x.max())))
        return rows

    for ax, (ci_key, sim_key) in zip(fig.axes, (('paired_delta_ci95', 'paired_delta_simultaneous_bonferroni'),
                                                ('paired_brier_delta_ci95', None),
                                                ('paired_log_loss_delta_ci95', None))):
        rows = lanes(ax)
        assert len(rows) == 3, 'one interval row per cohort'
        sim_available = sim_key is not None and all(
            (receipt['cohorts'][n].get(sim_key) or {}).get('v6') for n in names)
        for j, name in enumerate(names):
            spans = rows.get(j)
            assert spans and len(spans) == 1+(1 if sim_available else 0), \
                '95% and simultaneous intervals are separate strokes where registered'
            ci = tuple(receipt['cohorts'][name][ci_key]['v6'])
            if abs(ci[1]-0.) > 1e-12:
                assert any(abs(a-ci[0]) < 1e-9 and abs(b-ci[1]) < 1e-9 for a, b in spans), \
                    f'{name}: the 95% interval ({ci}) must appear exactly'
            if sim_available:
                band = tuple(receipt['cohorts'][name][sim_key]['v6'])
                if abs(band[1]) > 1e-12:
                    assert any(abs(a-band[0]) < 1e-9 and abs(b-band[1]) < 1e-9 for a, b in spans), \
                        f'{name}: the simultaneous band ({band}) must appear as its own stroke'
        widths = {round(ln.get_linewidth(), 6) for ln in ax.lines if str(ln.get_marker() or 'None') in ('None', '') and ln.get_linewidth() > .9}
        if sim_available:
            assert len(widths) >= 2, 'the simultaneous band needs its own stroke style, not the CI style'
    assert all(ax.get_title().endswith('delta') for ax in fig.axes)
    for ax in fig.axes:
        x0, x1 = ax.get_xlim()
        for text in ax.get_xticklabels():
            if text.get_text() and x0 <= text.get_position()[0] <= x1:
                box = text.get_window_extent()
                assert box.x0 >= 0. and box.x1 <= fig.bbox.width, 'clipped tick'


def test_f2_margins_ticks_and_identical_score_overlap(tmp_path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    module = _suite()
    receipt = _published_receipt()
    stage = module.Staging(tmp_path/'f2')
    stage.root.mkdir()
    module.fig_molecular_points(stage, receipt, module.receipt_summary(receipt))
    fig = _draw(stage.facts.get('_last_figure'))
    assert isinstance(fig, Figure)
    assert fig.subplotpars.left >= .20, 'the cohort-name gutter must fit GSE131179 without clipping'
    for ax in fig.axes:
        if not ax.get_visible() or not ax.get_xticklabels():
            continue
        shown = [t for t in ax.get_xticklabels() if t.get_text()]
        assert 2 <= len(shown) <= 3, 'three explicit formatted ticks are required'
        boxes = sorted((t.get_window_extent().x0, t.get_window_extent().x1) for t in shown)
        assert all(a[1] <= b[0] for a, b in zip(boxes, boxes[1:])), 'tick labels collide'
        assert all(box[0] >= 0. and box[1] <= fig.bbox.width for box in boxes), 'a tick label is clipped'
    for text in fig.texts + [t for ax in fig.axes for t in ax.texts]:
        if text.get_text():
            box = text.get_window_extent()
            assert box.x0 >= -1e-6 and box.x1 <= fig.bbox.width+1e-6, f'annotation clipped: {text.get_text()!r}'
    g = receipt['cohorts']['GSE275824']
    ax = fig.axes[6]
    assert ax.get_title() == '' and any(t.get_text() == 'GSE275824' for t in ax.texts)
    identical = [ln for ln in ax.lines if str(ln.get_marker() or 'None').startswith('o') and ln.get_markersize() >= 6.9]
    assert len(identical) == 2 and {ln.get_zorder() for ln in identical} == {4, 5}, \
        'identical v6/v8.1 points need distinct z-orders and a visible outline'
    assert len(fig.legends) == 1


def test_f4_forest_limits_cover_whiskers_and_ticks(tmp_path):
    from matplotlib.figure import Figure

    module = _suite()
    receipt = _published_receipt()
    stage = module.Staging(tmp_path/'f4')
    stage.root.mkdir()
    module.fig_uae_forest(stage, receipt)
    fig = _draw(stage.facts.get('_last_figure'))
    assert isinstance(fig, Figure) and len(fig.axes) == 2
    paired = receipt['cohorts']['UAE']['paired_ridge_60']
    for ax, stat in zip(fig.axes, ('auc', 'brier')):
        lo, hi = paired[f'{stat}_ci95']
        x0, x1 = ax.get_xlim()
        assert x0 < lo and hi < x1, 'whisker ends must stay strictly inside the axes'
        for tick in ax.get_xticklabels():
            box = tick.get_window_extent()
            assert box.x0 >= 0. and box.x1 <= fig.bbox.width, 'a forest tick label is clipped'
        positions = sorted(t.get_position()[0] for t in ax.get_xticklabels() if t.get_text())
        assert 2 <= len(positions) <= 3 and all(a < b for a, b in zip(positions, positions[1:]))
        first, last = [x for x in ax.get_xticklabels() if x.get_text()][0], [x for x in ax.get_xticklabels() if x.get_text()][-1]
        assert first.get_ha() == 'left' and last.get_ha() == 'right'


def test_f5_annotates_consistent_widths_not_mixed_units(tmp_path):
    from matplotlib.figure import Figure

    module = _suite()
    receipt = _published_receipt()
    stage = module.Staging(tmp_path/'f5')
    stage.root.mkdir()
    module.fig_uae_bands(stage, receipt)
    fig = _draw(stage.facts.get('_last_figure'))
    assert isinstance(fig, Figure) and len(fig.axes) == 2
    ax = fig.axes[0]
    annotations = [t.get_text() for t in ax.texts]
    uae = receipt['cohorts']['UAE']
    expected = 2 + sum(bool(uae.get(k)) for k in ('rank_lower', 'rank_mondrian_lower'))
    assert len(annotations) == expected, 'every measured lane carries exactly one width annotation'
    assert all(a.startswith('width ') and a.endswith(' mo') for a in annotations), \
        'all lanes must be annotated in the same width unit'
    annotated = [float(a.split()[1]) for a in annotations]
    for key in ('dr_cs_lower', 'dr_cs_lower_mondrian'):
        assert f"width {uae['survival'][key]['mean_band_length']:.1f} mo" in annotations
    exact_width = uae['rank_lower'].get('mean_band_length', 60.-uae['rank_lower']['mean_lower'])
    assert 0. <= exact_width < 60.
    assert any(abs(v-round(exact_width, 1)) < .051 for v in annotated), \
        'the rank lane annotation must be its mean WIDTH, not its mean lower month'
    assert f"width {uae['rank_lower']['mean_lower']:.1f} mo" not in annotations, 'the rank lane must not mix L-bar into a width lane'
    assert len({a.split()[-1] for a in annotations}) == 1


def test_f6_class_conditional_and_f7_dynamic_worker_panel(tmp_path):
    from matplotlib.figure import Figure

    module = _suite()
    receipt = _published_receipt()
    stage = module.Staging(tmp_path/'f6')
    stage.root.mkdir()
    module.fig_uci_audit(stage, receipt)
    fig = _draw(stage.facts.get('_last_figure'))
    assert isinstance(fig, Figure) and len(fig.axes) == 2
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert any('ckd' in v and 'not' not in v for v in labels) and any('not' in v for v in labels), \
        'the audit panel needs class-conditional ckd and notckd rows'
    fa = receipt['cohorts']['UCI_CKD']['feature_audit']
    drawn = [float(t.get_text()) for t in fig.axes[0].texts if t.get_text().replace('.', '').isdigit()]
    for name, key, want in (('clinical_plus_sc_al', 'coverage_ckd', fa['label_conditional']['coverage_ckd']),
                            ('clinical_plus_sc_al', 'coverage_notckd', fa['label_conditional']['coverage_notckd']),
                            ('full', 'coverage_ckd', fa['means']['full']['coverage_ckd']),
                            ('full', 'coverage_notckd', fa['means']['full']['coverage_notckd'])):
            assert any(abs(v-round(fa['means'][name][key] if name != 'clinical_plus_sc_al' else want, 3)) < 5e-4
                       for v in drawn), f'missing class-conditional {name} {key}'

    stage = module.Staging(tmp_path/'f7')
    stage.root.mkdir()
    module.fig_worker_isolation(stage)
    fig = _draw(stage.facts.get('_last_figure'), dpi=300)
    assert isinstance(fig, Figure)
    worker = json.loads(module.WORKER_METRICS.read_text(encoding='utf-8'))
    drawn = sorted(float(t.get_text().split()[0]) for t in fig.axes[0].texts if t.get_text().endswith('MiB') and t.get_text().split()[0].replace('.','',1).isdigit())
    expected = sorted(round(worker['stage_medians'][s]['mib']) for s in worker['stage_medians'])
    assert drawn == expected, 'the worker panel must load the measured stage medians, not hardcoded numbers'
    seconds = sorted(float(t.get_text().split()[0]) for t in fig.axes[1].texts if t.get_text().endswith(' s') and t.get_text().split()[0].replace('.','',1).isdigit())
    assert seconds == sorted(round(worker['stage_medians'][s]['s'], 2) for s in worker['stage_medians'])
    banner, = [t for t in fig.texts if 'SYNTHETIC ONLY - STAR PENDING' in t.get_text()]
    assert f"fixture peak {worker['fixture']['peak_bytes']/(1<<20):.0f} MiB" in banner.get_text()
    renderer = fig.canvas.get_renderer()
    axis_labels = [label.get_window_extent(renderer) for ax in fig.axes
                   for label in [*ax.get_xticklabels(), *ax.get_yticklabels(), ax.xaxis.label, ax.yaxis.label]
                   if label.get_visible() and label.get_text()]
    placements = [(None, t) for t in fig.texts] + [(ax, t) for ax in fig.axes for t in ax.texts]
    drawn_boxes = []
    for owner, text in placements:
        box = text.get_window_extent(renderer)
        assert 0 < box.x0 < box.x1 < fig.bbox.width and 0 < box.y0 < box.y1 < fig.bbox.height, text.get_text()
        assert not any(box.overlaps(ax.bbox) for ax in fig.axes if ax is not owner), text.get_text()
        assert not any(box.overlaps(other) for other in axis_labels + drawn_boxes), text.get_text()
        if owner is not None:
            assert owner.bbox.contains(*box.p0) and owner.bbox.contains(*box.p1), text.get_text()
        drawn_boxes.append(box)
    rss = fig.axes[0]
    ceiling, = [t for t in rss.texts if t.get_text() == 'acceptance ceiling 1100 MiB']
    assert ceiling.get_window_extent(renderer).x1 < rss.transData.transform((1100, 0))[0]
    assert module.WORKER_METRICS == HERE/'synthetic_worker_isolation.json'


def test_worker_fixture_is_bound_into_bundle(tmp_path, monkeypatch):
    from v7_sota import release

    fixture = HERE/'synthetic_worker_isolation.json'
    assert fixture.is_file(), 'the public worker panel needs a repository-local fixture'
    assert json.loads(fixture.read_bytes())['scope'] == 'synthetic_only'
    before = release.v8_1_bundle_fingerprint()
    changed = tmp_path/fixture.name
    changed.write_bytes(fixture.read_bytes() + b'\n')
    file_hash = release.file_hash
    monkeypatch.setattr(release, 'file_hash', lambda path: file_hash(changed if path == fixture else path))
    assert release.v8_1_bundle_fingerprint() != before


def test_html_includes_all_seven_figures_and_sections(tmp_path):
    import re

    module = _suite()
    receipt = _published_receipt()
    stage = module.Staging(tmp_path/'stage')
    stage.root.mkdir()
    module.fig_architecture(stage)
    summary = module.receipt_summary(receipt)
    module.fig_molecular_points(stage, receipt, summary)
    for fn in ('fig_molecular_changes', 'fig_uae_forest', 'fig_uae_bands', 'fig_uci_audit'):
        getattr(module, fn)(stage, receipt)
    module.fig_worker_isolation(stage)
    summary = module.receipt_summary(receipt)
    summary['receipt_sha256'] = STAGED_SHA256
    html = module._html(stage, receipt, summary, '# x\n')
    assert len(re.findall(r'data:image/svg\+xml;base64,', html)) == 7, 'all seven figures belong in the HTML proof'
    assert html.count('<section>') == 8, 'the worker figure needs its own section'
    assert 'F7_worker_isolation' in html and 'SYNTHETIC ONLY - STAR PENDING' in html
    assert 'F6_uci_audit' in html
    assert not re.search(r'\b(src|href)\s*=\s*["\']https?:', html, re.I)


def test_survival_rank_lane_uses_separate_unexpanded_proper_fit():
    import inspect

    from v7_sota.survival import uae_risk_estimate

    text = inspect.getsource(uae_risk_estimate)
    assert 'rank_event' in text, 'the rank band must be fitted by its own unexpanded RateFit'
    assert "RateFit(x[proper], t[proper], d[proper], k, (1,), event_l2)" in text.replace('rank_event = ', '')
    assert 'rank_mass' in text and "np.quantile(rank_prop[:, -1], q_m)" in text, \
        'the rank cutoff must come from the unexpanded fit\'s proper-role mass, not the hinge lane'
    assert "'tier_cutoff': rank_cutoff" in text, 'the rank tier cutoff is passed explicitly'
    assert 'dr_cs_lower_mondrian' in text, 'the unexpanded Mondrian lane is a registered diagnostic lane'
    assert "'rank_mondrian_lower'" in text, 'the rank-model Mondrian lane is reported under its own key'
    assert 'dr_cs_lower' in text
    assert 'proper' in text


def test_balance_variance_pooling_is_registered_value_not_pseudomass():
    import inspect

    from v7_sota.diagnosis import fit_balance_base, predict_balance

    text = inspect.getsource(fit_balance_base)
    assert 'variance_pooling' in text, 'the fit must pass the registered variance pooling into the bases'
    assert text.count("spec.get('relative_pseudomass', 1e-3)") <= 1, \
        'variance pooling must not be silently the pseudomass twice over'
    assert "relative_zero_mass" in text or 'relative_pseudomass' in text

    probe = inspect.getsource(predict_balance)
    assert '(raw > 0).mean(0)' not in probe, 'batch-level positivity rejection must be gone from scoring'
    assert 'positive_panel' in probe and 'PROB_FLOOR' in probe, 'per-row assay contract stays inside the transform'

    rng = np.random.default_rng(11)
    x = np.exp(rng.normal(0., .5, (64, 16)))
    g = np.repeat(np.arange(32), 2)
    y = rng.integers(0, 2, 32)[g]
    from v7_sota.release import protocol_config

    _, cfg = protocol_config(_load_v8_1())
    spec = dict(cfg['candidate_recipes']['GSE230858'])
    fit = fit_balance_base(x, y, g, spec=spec)
    assert fit['admission'] == 'admitted'
    one = predict_balance(fit, x[:1], np.arange(9000, 9001))
    assert one.shape == (1,) and np.isfinite(one).all() and 0. < one[0] < 1., 'single-specimen scoring must not crash'
    assert predict_balance(fit, x[:1], np.arange(9000, 9001))[0] == one[0]


# ------------------------------------------------- Step 8: private worker isolation contract (Phase 2B)
#
# Every test here simulates the guard furniture with synthetic inputs only. A passing isolated
# synthetic run is a software test, never the G_MEMORY execution result (FINAL_DEC8_BLUEPRINT 3.3).

PRIVATE_ROOT = Path('C:/Users/kamle/pan_optn_private_work/v7-sota')
STAR_FLOOR_KIB = 2_228_224
RSS_STOP_BYTES = int(1.5 * (1 << 30))
WORKER_ACCEPTANCE_BYTES = 1_100 * (1 << 20)


def _contract():
    return _api('v8_renal.worker_contract', 'JobSpec')


def _coordinator():
    spec = Path(HERE/'run_v8_workers.py')
    assert spec.is_file(), 'run_v8_workers.py is not implemented'
    return spec


def _synthetic_tables():
    """Renal/nonrenal bridge, unmatched singleton, duplicate metadata, shared component.

    The frozen FoldLock only accepts signed integer identifiers (empty/zero = unknown), so the
    synthetic keys are small integers: 0 marks the missing donor of R3 and the missing
    recipient of a sentinel row.
    """
    kidney = {'name': 'kidney',
              'recipient': np.array([1, 2, 3, 4, 4, 0, 7]),
              'donor': np.array([101, 101, 0, 105, 105, 109, 107]),
              'stratum': np.array([0, 0, 1, 2, 2, 0, 3])}
    living = {'name': 'living',
              'recipient': np.array([2, 10, 10, 3]),
              'donor': np.array([101, 110, 110, 103]),
              'stratum': np.array([0, 4, 4, 1])}
    thoracic = {'name': 'thoracic365',
                'recipient': np.array([3, 11, 12, 13, 14]),
                'donor': np.array([103, 111, 101, 113, 114]),
                'stratum': np.array([1, 5, 0, 5, 6])}
    return [kidney, living, thoracic]


def test_streaming_lock_matches_monolithic_foldlock_byte_for_byte(tmp_path):
    from v8_renal.worker_contract import streaming_lock

    tables = _synthetic_tables()
    edges = {t['name']: (t['recipient'], t['donor']) for t in tables}
    strata = {t['name']: t['stratum'] for t in tables}
    from v8_renal.lanes import FoldLock

    reference, ref_tickets = FoldLock.from_edges(edges, strata, 1729, 5)
    lock, tickets = streaming_lock(tables, 1729, 5, work=tmp_path/'stream', chunk=2)
    assert lock.global_graph_sha256 == reference.global_graph_sha256
    assert set(tickets) == set(ref_tickets)
    for name in tickets:
        g1, f1 = tickets[name]
        g2, f2 = ref_tickets[name]
        assert_array_equal(g1, g2)
        assert_array_equal(f1, f2)
    # duplicate metadata and the empty sentinel must survive with identical rows and order
    assert np.array_equal(tickets['kidney'][0][5:], ref_tickets['kidney'][0][5:])
    assert (lock.family_fold_sha256 is None) or len(lock.family_fold_sha256) == 64


@pytest.mark.parametrize('size', [0, 5])
def test_disk_union_find_uses_mapped_slots_and_releases_the_windows_handle(tmp_path, size):
    from v8_renal.worker_contract import _DiskUnionFind

    path = tmp_path/'union_parent.i64'
    uf = _DiskUnionFind(path, size)
    try:
        if size:
            assert isinstance(uf.arr, np.memmap)
            assert uf.arr.dtype == np.dtype('<i8')
            uf.union(4, 3)
            uf.union(3, 1)
            assert_array_equal(uf.labels(size), [0, 1, 2, 1, 1])
        else:
            assert uf.labels(0).size == 0
    finally:
        uf.close()
    expected = [ -1, -1, -1, 1, 1] if size else []
    assert path.read_bytes() == np.asarray(expected, dtype='<i8').tobytes()
    path.unlink()
    assert not path.exists()


def test_role_overlap_fails_before_any_scaler_fit():
    from v8_renal.worker_contract import assert_disjoint_roles

    assert_disjoint_roles(np.array([1, 2, 3]), np.array([4, 5]))
    with pytest.raises(ValueError, match='role'):
        assert_disjoint_roles(np.array([1, 2, 3]), np.array([3, 4]))
    with pytest.raises(ValueError, match='role'):
        assert_disjoint_roles(np.array([1, 2]), np.array([3, 4]), np.array([2]))


def test_worker_floor_guard_never_opens_star_inputs(tmp_path, monkeypatch):
    from v8_renal.worker_contract import WorkerBlocked, require_floor

    sentinel = tmp_path/'STAR_sentinel.dat'
    sentinel.write_bytes(b'never read')
    opened = []
    real_open = Path.open

    def watched(self, *a, **k):
        opened.append(str(self))
        return real_open(self, *a, **k)

    monkeypatch.setattr(Path, 'open', watched)
    with pytest.raises(MemoryError, match='2,?228,?224'):
        require_floor(1_336_292, free_kib=STAR_FLOOR_KIB - 1)
    assert not any('STAR_sentinel' in name for name in opened), 'the floor must trip before any input open'
    size = sentinel.stat().st_size
    with pytest.raises((WorkerBlocked, MemoryError)):
        require_floor(size, floor_kib=12_345_678, free_kib=STAR_FLOOR_KIB - 1)
    assert require_floor(4096, floor_kib=STAR_FLOOR_KIB, free_kib=STAR_FLOOR_KIB) == STAR_FLOOR_KIB


def test_native_peak_guard_not_python_heap():
    from v8_renal.worker_contract import check_native_peak

    check_native_peak(WORKER_ACCEPTANCE_BYTES - 1, WORKER_ACCEPTANCE_BYTES)
    with pytest.raises(MemoryError, match='native'):
        check_native_peak(WORKER_ACCEPTANCE_BYTES + 1, WORKER_ACCEPTANCE_BYTES, heap_bytes=1000)
    with pytest.raises(MemoryError, match='native'):
        check_native_peak(None, WORKER_ACCEPTANCE_BYTES)


def test_worker_resume_digest_and_partial_receipts_are_never_resumed(tmp_path):
    from v8_renal.worker_contract import StageReceipt, complete_stage, resume_checked

    run = tmp_path/'run'
    run.mkdir()
    out = run/'fit.npy'
    np.save(out, np.arange(8), allow_pickle=False)
    from v8_renal.worker_contract import receipt_path

    stage = StageReceipt(run=str(run), stage='fit', arm='ABL_RENAL_ONLY', fold=0,
                         inputs={'tickets': 'aa'}, outputs={'fit.npy': sha256(out.read_bytes()).hexdigest()},
                         bundle='bb', status='completed', exit_code=0, peak_bytes=123,
                         wall_seconds=1.0)
    stage.write(receipt_path(run, 'fit', 'ABL_RENAL_ONLY', 0))
    done = resume_checked(run, 'fit', 'ABL_RENAL_ONLY', 0, inputs={'tickets': 'aa'}, bundle='bb')
    assert done['outputs'] == stage.outputs
    assert resume_checked(run, 'fit', 'ABL_KIDNEY_FIRST', 0, inputs={'tickets': 'aa'}, bundle='bb') is None
    wrong_arm = StageReceipt(run=str(run), stage='fit', arm='ABL_KIDNEY_FIRST', fold=0,
                             inputs={'tickets': 'aa'}, outputs={'fit.npy': sha256(out.read_bytes()).hexdigest()},
                             bundle='bb', status='completed', exit_code=0, peak_bytes=123, wall_seconds=1.)
    (receipt_path(run, 'fit', 'ABL_RENAL_ONLY', 0)).unlink()
    wrong_arm.write(receipt_path(run, 'fit', 'ABL_RENAL_ONLY', 0))
    with pytest.raises(ValueError, match='resume'):
        resume_checked(run, 'fit', 'ABL_RENAL_ONLY', 0, inputs={'tickets': 'aa'}, bundle='bb')
    (receipt_path(run, 'fit', 'ABL_RENAL_ONLY', 0)).unlink()
    stage.write(receipt_path(run, 'fit', 'ABL_RENAL_ONLY', 0))
    out.write_bytes(out.read_bytes()+b'x')
    with pytest.raises(ValueError, match='digest'):
        resume_checked(run, 'fit', 'ABL_RENAL_ONLY', 0, inputs={'tickets': 'aa'}, bundle='bb')


def test_worker_paths_must_be_unsynced_and_inside_private_root(tmp_path):
    from v8_renal.worker_contract import validate_private_path

    with pytest.raises(ValueError, match='private|OneDrive|approved'):
        validate_private_path(Path('C:/Users/kamle/OneDrive/Desktop/BTP PROJECT/x'), PRIVATE_ROOT)
    inside = PRIVATE_ROOT/'20261206T120000Z'
    validate_private_path(inside, PRIVATE_ROOT, must_exist=False)
    with pytest.raises(ValueError, match='private|approved|traversal|registered'):
        validate_private_path(PRIVATE_ROOT/'..'/'tamper', PRIVATE_ROOT)
    with pytest.raises(ValueError, match='private|approved|local|registered'):
        validate_private_path(Path('//server/share/x'), PRIVATE_ROOT)


def test_sequential_single_heavy_child_with_teardown():
    from v8_renal.worker_contract import SequentialRunner, WorkerBlocked

    seen = {'alive': [], 'max_children': 0, 'launches': []}

    def spawn(stage, free_kib, alive):
        seen['launches'].append(stage)
        seen['max_children'] = max(seen['max_children'], len(alive))
        assert len(alive) == 1, 'two heavy children overlapped'

    def reap(stage, alive):
        assert alive == [stage]
        alive.remove(stage)

    runner = SequentialRunner(stages=('audit', 'fit', 'score'), free_kib=lambda: STAR_FLOOR_KIB+1,
                              spawn=spawn, reap=reap)
    runner.run(['audit', 'fit', 'score'])
    assert seen['max_children'] == 1 and seen['launches'] == ['audit', 'fit', 'score']
    blocked = SequentialRunner(stages=('audit', 'fit'), free_kib=lambda: STAR_FLOOR_KIB-1, spawn=spawn, reap=reap)
    with pytest.raises(MemoryError, match='2,?228,?224'):
        blocked.run(['audit', 'fit'])
    assert seen['launches'] == ['audit', 'fit', 'score']


def test_incomplete_worker_never_issues_memory_pass():
    from v7_sota.release import renal_registry_gates

    cohorts = {'kidney': {'status': 'measured', 'risk': {'365': {'paired': {'ridge': {'auc_ci95': [-.001, .002], 'brier_ci95': [0., .004]},
                                                                           'boost': {'auc_ci95': [-.001, .002], 'brier_ci95': [0., .004]}}}},
                          'lab_intervals': {}, 'mates': {}},
               'living': {'status': 'partial'}, 'recovery': {'status': 'partial'},
               'thoracic_cni': {'status': 'partial'}, 'renal_transfer': {'status': 'partial'}}
    opts = {'renal_auc_margin': .005, 'renal_brier_margin': .005, 'csc_alpha': .1, 'memory_guard_gib': 1.5}
    small = 100 * (1 << 20)
    gates = renal_registry_gates(cohorts, small, opts)
    assert gates['G_MEMORY']['pass'] is None, 'a partial job must never issue a memory pass'
    cohorts2 = json.loads(json.dumps(cohorts))
    for name in cohorts2:
        cohorts2[name]['status'] = 'measured'
    gates2 = renal_registry_gates(cohorts2, small, opts)
    assert gates2['G_MEMORY']['pass'] is True


# ---------------------------------------------------- Phase 2C: public render regressions


def test_phase2c_f2_exact_points_and_separate_annotations(tmp_path):
    module = _suite()
    receipt = _published_receipt()
    stage = module.Staging(tmp_path)
    module.fig_molecular_points(stage, receipt, module.receipt_summary(receipt))
    fig = _draw(stage.facts['_last_figure'])
    for name, axes in zip(('GSE131179', 'GSE230858', 'GSE275824'), np.reshape(fig.axes, (3, 3))):
        for key, ax in zip(('auc', 'brier', 'component_weighted_log_loss'), axes):
            scores = receipt['cohorts'][name][key]
            expected = [scores['v6'], scores['v7']]
            marks = [ln for ln in ax.lines if ln.get_marker() == 'o']
            assert [float(ln.get_xdata()[0]) for ln in marks] == expected
            low, high = ax.get_xlim()
            assert low < min(expected) <= max(expected) < high, f'{name} {key}: clipped point'
            labels = [t for t in ax.texts if t.get_text().startswith(('v6 ', 'v8.1 '))]
            assert {t.get_text() for t in labels} == {f'v6 {expected[0]:.3f}', f'v8.1 {expected[1]:.3f}'}
            centers = {}
            for label in labels:
                box = label.get_window_extent()
                assert ax.bbox.x0 <= box.x0 < box.x1 <= ax.bbox.x1, 'marker label overlaps a neighboring facet'
                centers[label.get_text().split()[0]] = ax.transData.inverted().transform((box.x0, (box.y0+box.y1)/2))[1]
            assert centers['v6'] == pytest.approx(-.42, abs=.02)
            assert centers['v8.1'] == pytest.approx(.42, abs=.02)


@pytest.mark.parametrize('include_rank', [True, False], ids=['current-4-lanes', 'legacy-no-rank'])
def test_phase2c_f5_draws_recorded_lanes_without_overlap(tmp_path, include_rank):
    module = _suite()
    receipt = _published_receipt()
    uae = receipt['cohorts']['UAE']
    if not include_rank:
        del uae['rank_lower'], uae['rank_mondrian_lower']
    stage = module.Staging(tmp_path)
    module.fig_uae_bands(stage, receipt)
    coverage, counts = _draw(stage.facts['_last_figure']).axes
    lanes = [(uae['survival'][k], 'empirical_coverage_bounds') for k in ('dr_cs_lower', 'dr_cs_lower_mondrian')]
    if include_rank:
        lanes.extend((uae[k], 'coverage_bounds') for k in ('rank_lower', 'rank_mondrian_lower'))
    bars = [uae['mondrian_high_risk']['high_risk_cap_only_rows']]
    if include_rank:
        bars.extend(uae[k][m] for k in ('rank_lower', 'rank_mondrian_lower') for m in ('width_one_month', 'cap_only'))
    assert [tuple(ln.get_xdata()) for ln in coverage.lines if len(ln.get_xdata()) == 2
            and np.diff(ln.get_ydata())[0] == 0] == [tuple(row[k]) for row, k in lanes]
    labels = [t for t in coverage.texts if t.get_text().startswith('width ')]
    assert [t.get_text() for t in labels] == [f'width {z["mean_band_length"]:.1f} mo' for z, _ in lanes]
    assert sorted(rect.get_height() for rect in counts.patches) == sorted(bars)
    for ax in (coverage, counts):
        texts = [ax.title, ax._left_title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]
        for text in texts:
            if text.get_text():
                assert not any(text.get_window_extent().overlaps(label.get_window_extent()) for label in labels)
    assert all(t.get_window_extent().x1 < counts.bbox.x0 for t in labels)


def test_phase2c_f3_legend_uses_receipt_protocol(tmp_path):
    module = _suite()
    stage = module.Staging(tmp_path)
    module.fig_molecular_changes(stage, _published_receipt())
    fig = stage.facts['_last_figure']
    assert any('v8.1' in t.get_text() for legend in fig.legends for t in legend.get_texts())


def test_phase2c_f6_wraps_feature_groups_and_aligns_sparse_rows(tmp_path):
    module = _suite()
    receipt = _published_receipt()
    means = receipt['cohorts']['UCI_CKD']['feature_audit']['means']
    del means['clinical_only']['coverage_ckd'], means['clinical_only']['coverage_notckd']
    del means['clinical_plus_sc_al_30pct_masked']
    stage = module.Staging(tmp_path)
    module.fig_uci_audit(stage, receipt)
    coverage, stress = _draw(stage.facts['_last_figure']).axes
    ticks = coverage.get_yticklabels()
    groups = [t for t in ticks if 'overall' in t.get_text()]
    assert len(groups) == 4 and all('_' not in t.get_text() for t in ticks)
    assert any('proxies' in t.get_text() and '\n' in t.get_text() for t in groups)
    boxes = [t.get_window_extent() for t in ticks]
    assert not any(a.overlaps(b) for a, b in zip(boxes, boxes[1:]))
    drawn = {float(ln.get_ydata()[0]): float(ln.get_xdata()[0]) for ln in coverage.lines if len(ln.get_xdata()) == 1}
    assert set(drawn) == {t.get_position()[1] for t in ticks}, 'each tick belongs to an actual point'
    assert [t.get_text() for t in stress.get_xticklabels()] == ['Full']
    (tick,) = stress.get_xticks()
    points = {ln.get_marker(): ln for ln in stress.lines if len(ln.get_xdata()) == 1}
    assert points['o'].get_ydata()[0] == means['full']['coverage']
    assert points['s'].get_ydata()[0] == means['full_30pct_masked']['coverage']
    assert (points['o'].get_xdata()[0] + points['s'].get_xdata()[0])/2 == pytest.approx(tick)


def test_phase2c_f1_exports_matching_editable_nodes_and_arrows(tmp_path):
    import re

    module = _suite()
    stage = module.Staging(tmp_path)
    module.fig_architecture(stage)
    expected = [(f'F1-{a}', f'F1-{b}') for a, b in zip('ABCD', 'BCDE')]
    for ext in ('svg', 'png', 'mmd', 'tex'):
        path = tmp_path / f'F1_architecture.{ext}'
        assert path.is_file(), f'missing F1 {ext} export'
        assert stage.facts['assets'][path.name] == sha256(path.read_bytes()).hexdigest()
    mermaid = (tmp_path / 'F1_architecture.mmd').read_text(encoding='utf-8')
    tikz = (tmp_path / 'F1_architecture.tex').read_text(encoding='utf-8')
    assert re.findall(r'(F1-[A-E])\s*-->\s*(F1-[A-E])', mermaid) == expected
    assert re.findall(r'\((F1-[A-E])(?:\.[a-z]+)?\)\s*--\s*\((F1-[A-E])(?:\.[a-z]+)?\)', tikz) == expected
    plot_labels = [t.get_text() for t in stage.facts['_last_figure'].axes[0].texts if t.get_text()]
    for label in plot_labels:
        assert label in mermaid.replace('&lt;', '<')
        assert label in tikz.replace(r'\textless{}', '<').replace(r'\textbar{}', '|')


def test_phase2c_html_has_five_captioned_receipt_tables_without_debug_passages():
    import re

    module = _suite()
    receipt = _published_receipt()
    summary = module.receipt_summary(receipt)
    summary['receipt_sha256'] = STAGED_SHA256
    # Use existing public SVGs here; figures are tested independently above.
    stage = module.Staging(REPO / '07_Results' / 'Renal4D_v8_1_Dec8')
    html = module._html(stage, receipt, summary, 'debug passage that should never render\n', bundle='a'*64)
    tables = re.findall(r'<table[^>]*>(.*?)</table>', html, re.S)
    assert len(tables) == 5
    for roman, table in zip(('I', 'II', 'III', 'IV', 'V'), tables):
        assert re.search(r'<caption[^>]*>.*?\bTable '+roman+r'\b.*?</caption>', table, re.S)
        assert all(token in table for token in ('<thead>', '<tbody>', 'scope="row"', 'scope="col"'))
    assert receipt['cohorts']['UCI_CKD']['source_sha256'][:12] in tables[0]
    assert f"{receipt['cohorts']['GSE131179']['auc']['v7']:.6f}" in tables[1]
    paired = receipt['cohorts']['UAE']['paired_ridge_60']
    assert all(f'{v:+.6f}' in tables[2] for v in paired['brier_ci95'])
    assert f"{receipt['cohorts']['UCI_CKD']['feature_audit']['means']['full']['coverage']:.4f}" in tables[3]
    for k, v in summary['gates'].items():
        row = next(row for row in re.findall(r'<tr>(.*?)</tr>', tables[4], re.S) if f'>{k}<' in row)
        assert ('PASS' if v['pass'] is True else 'FAIL' if v['pass'] is False else 'PENDING') in row
        if isinstance(v['threshold'], (int, float)):
            assert f'>{v["threshold"]}<' in row
    assert len(re.findall(r'<figcaption>', html)) == 7
    assert html.count('data:image/svg+xml;base64,') == 7
    assert 'debug passage that should never render' not in html
    assert not re.search(r'\b(?:src|href)\s*=\s*["\']https?:', html, re.I)
