"""Public/synthetic regressions for the locked Renal-4D experiment."""

from importlib import import_module
import os
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.special import expit

IMPL = Path(__file__).resolve().parent
sys.path.insert(0, str(IMPL))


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


def _torch():
    module = (import_module('torch') if os.environ.get('V7_REQUIRE_TORCH') == '1' else pytest.importorskip('torch'))
    if module.get_num_threads() != 1:
        module.set_num_threads(1)
    return module


def test_multinomial_identity():
    torch = _torch()
    mass = _api('v7_sota.network', 'torch_horizon_probabilities')
    from v7_sota.survival import rates_to_daily

    rates = np.random.default_rng(3).gamma(2., .5, (20_000, 3)) * .01
    total = rates.sum(1, keepdims=True)
    scores = torch.from_numpy(np.c_[np.zeros(len(rates)), rates_to_daily(rates)][:, None, :])
    expected = np.c_[np.exp(-total), rates / total * -np.expm1(-total)]
    actual = mass(scores, torch.ones((len(rates), 1), dtype=torch.float64)).numpy()
    assert np.max(abs(actual - expected)) < 1e-14
    assert np.max(abs(actual.sum(1) - 1.)) < 1e-14


def test_proper_multinomial_loss_detects_cause2():
    torch = _torch()
    from v7_sota.network import _horizon_penalty

    true = np.array([.65, .20, .15])
    wrong = np.array([.50, .20, .30])
    group = torch.zeros(4, dtype=torch.long)
    target = torch.tensor([[0], [1], [2], [-1]])
    weights = torch.tensor([*true, 0.], dtype=torch.float64)[:, None]
    cfg = {'crnll_aux': 1., 'brier_aux': 0., 'rank_aux': 0.}
    def loss(p):
        z = torch.tensor(np.tile(p, (4, 1, 1)), requires_grad=True)
        score = _horizon_penalty(z, group, target, weights, cfg)
        score.backward()
        assert torch.isfinite(z.grad).all() and not torch.any(z.grad[-1])
        return score.item()

    assert loss(true) == pytest.approx(-(true @ np.log(true)))
    assert loss(wrong) - loss(true) == pytest.approx(true @ np.log(true / wrong))
    assert loss(wrong) > loss(true) and wrong[1] == true[1]


def test_deferred_identity():
    contrast = _api('v8_renal.paired', 'deferred_brier')
    rng = np.random.default_rng(9)
    y = rng.integers(2, size=(20, 400))
    f, g = rng.random((2, *y.shape))
    exact = ((y - f)**2).mean(-1) - ((y - g)**2).mean(-1)
    assert np.max(abs(exact - contrast(f, g, y).mean(-1))) < 1e-15


def test_paired_component_bootstrap_counts_repeats_and_unknown_rows():
    paired = _api('v8_renal.paired', 'paired_component_delta')
    y, w = np.array([0, 1, -1, 0, 1]), np.array([1., 2., 0., 2., 1.])
    g = np.array([0, 0, 1, 2, 2])
    p, b = np.array([.2, .7, .5, .6, .5]), np.array([.1, .5, .9, .5, .8])
    out = paired(p, b, y, w, g, n_boot=99, seed=144)
    diff = w * ((y-p)**2 - (y-b)**2)
    rng = np.random.default_rng(144)
    rows = [np.concatenate([np.flatnonzero(g == k) for k in d])
            for d in (rng.integers(3, size=3) for _ in range(99))]
    from sklearn.metrics import roc_auc_score
    auc_diff = []
    for i in rows:
        j = i[w[i] > 0]
        if np.unique(y[j]).size == 2:
            auc_diff.append(roc_auc_score(y[j], p[j], sample_weight=w[j]) -
                            roc_auc_score(y[j], b[j], sample_weight=w[j]))
    assert out['brier_delta'] == pytest.approx(diff.mean())
    assert_allclose(out['brier_ci95'], np.quantile([diff[i].mean() for i in rows], [.025, .975]))
    assert_allclose(out['auc_ci95'], np.quantile(auc_diff, [.025, .975]))


def _spline_mates():
    torch = _torch()
    from v7_sota.network import OrganNet

    torch.manual_seed(1305)
    days = [0, 1, 30, 90, 180, 365, 730, 1095, 1825]
    architecture = {'kind': 'linear', 'wide': True, 'rezero': True,
                    'spline_knots': [0, 30, 90, 365, 1825], 'spline_bin_edges': days}
    model = OrganNet((4, 4, 4), 1, 1, 8, len(days)-1, [2], .1,
                     architecture=architecture, family_widths=[(0, 0, 0)]).double()
    batch = {k: torch.randn(2, 4, dtype=torch.float64) for k in ('donor', 'recipient', 'compat')}
    batch['donor'][1] = batch['donor'][0]
    batch.update(task=torch.zeros(2, dtype=torch.long), history=torch.empty(2, 0, 1, dtype=torch.float64),
                 days=torch.empty(2, 0, dtype=torch.float64), present=torch.empty(2, 0, dtype=torch.bool))
    return model, batch


def test_pair_cancellation_exact():
    torch = _torch()
    model, batch = _spline_mates()
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    for _ in range(3):
        out = model(batch)
        assert 'log_rates' in out, 'continuous-time log-rate projection is missing'
        donor, recipient, compat, bias = out['blocks']
        assert torch.equal(donor[0], donor[1])
        assert torch.equal(donor, donor[:, :1, :1].expand_as(donor))
        assert_allclose((out['log_rates'][0]-out['log_rates'][1]).detach(),
                        ((recipient+compat)[0]-(recipient+compat)[1]).detach(), rtol=0, atol=1e-14)
        opt.zero_grad()
        (out['log_rates'][0].square().mean() + (1. + out['log_rates'][1]).square().mean()).backward()
        if not torch.any(donor):
            assert any(p.grad is not None and torch.any(p.grad) for p in model.wide_coeff)
        opt.step()
    assert torch.any(model(batch)['blocks'][0])


def test_spline_hazard_phase_continuity():
    torch = _torch()
    from v7_sota.network import torch_cif

    spline = _api('v7_sota.network', 'spline_basis')
    model, batch = _spline_mates()
    phase = [0., 30., 90., 365., 1825.]
    q = np.array([30., 90., 365.])
    assert_allclose(spline(q-1e-6, phase), spline(q+1e-6, phase), atol=1e-7, rtol=0)
    days = np.r_[0., (q[:, None] + np.array([-1e-6, 0., 1e-6])).ravel(), 1825.]
    with torch.no_grad():
        # A nonzero bias probes the actual forecast head, not a constant zero fixture.
        model.time_bias.weight.normal_()
        out = model(batch, hazard_days=days)
        z = out['log_rates'].numpy()
        assert np.ptp(z) > 0
        assert np.max(abs(np.diff(z[:, 1:-1].reshape(2, 3, 3, 2), axis=2))) < 1e-6
        assert torch.equal(out['blocks'][0][0], out['blocks'][0][1])
        bins = model(batch)['logits']
        edges = np.array([0, 1, 30, 90, 180, 365, 730, 1095, 1825])
        dt = np.clip(np.arange(1826)[:, None] - edges[:-1], 0, np.diff(edges))
        s = 1.-torch_cif(bins[:, None], torch.from_numpy(dt)).sum(-1)
        assert_array_equal(s[:, 0], [1., 1.])
        assert np.max(np.diff(s.numpy(), axis=1)) < 1e-14
        assert (s >= -1e-14).all()


def test_fresh_calibration_and_blend_gates():
    blend = _api('v7_sota.diagnosis', '_v2_probability_blend')
    from v7_sota.diagnosis import _lean_bases
    from v7_sota.release import configurations

    _, cfg = configurations()
    opts = cfg['diagnosis']
    passes = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        g = np.repeat(np.arange(160), 2)
        signal = rng.normal(size=160)[g] + (.2 + .1*(seed % 3))*rng.normal(size=len(g))
        y = rng.binomial(1, expit((seed % 5 - 2)*.2 + 1.4*signal))
        x = np.exp(rng.normal(0., .4, (len(g), 16)) + signal[:, None]*np.r_[np.ones(8), -np.ones(8)])
        a, b = g < 106, g >= 106
        p, w, meta = blend(x[a], y[a], g[a], x[b], g[b], 'positive_panel', seed, opts)
        bases = _lean_bases(x[a], y[a], g[a], x[b], 'positive_panel', seed, opts)
        assert_allclose(p, bases @ w, atol=1e-15, rtol=0)
        assert meta['calibration_slope'] == 1. and meta['temperature_sensitivity']['slope'] >= 1.
        assert meta['gain_folds'] == 4 and sum(w) == pytest.approx(1.)
        passes += int(np.mean((y[b]-p)**2) <= np.mean((y[b]-bases[:, 0])**2) + .005)
    assert passes >= 19, f'{passes}/20 synthetic seeds met the locked Brier tolerance against lean ridge'
    with pytest.raises(ValueError, match='recipient'):
        blend(x[a], y[a], g[a], x[a][:2], g[a][:2], 'positive_panel', 0, opts)


def test_auroc_decomposition_counts_cross_fold_ties():
    auc_parts = _api('v7_sota.diagnosis', '_auc_decomposition')
    got = auc_parts([0, 1, 0, 1], [.1, .2, .2, .15], [0, 0, 1, 1])
    assert got['within_pairs'] == got['between_pairs'] == 2
    assert got['within_auc'] == .5 and got['between_auc'] == .75
    assert got['pooled_auc'] == got['within_contribution'] + got['between_contribution'] == .625


def test_uae_continuous_month_clock_and_cap():
    risk = _api('v7_sota.survival', 'predict_uae_risk_at_month')
    mass_at_cap = _api('v7_sota.survival', 'uae_restricted_distribution')
    from v7_sota.events import day_records

    rates = np.array([[.025, .016, .013, .011, .008]])
    knots = [0, 6, 12, 24, 36, 60]
    hz = rates[0] @ [6, 6, 12, 12, 24]
    assert_allclose(risk(rates, knots, 60.), [-np.expm1(-hz)], atol=1e-12, rtol=0)
    mass = mass_at_cap(rates, knots)
    assert mass.shape == (1, 61) and mass[0, 0] == 0.
    assert_allclose(mass[0, [1, 59, 60]], [-np.expm1(-.025), np.exp(-(hz-.016))*-np.expm1(-.008), np.exp(-(hz-.008))])
    assert_allclose(mass.sum(1), [1.], atol=1e-14, rtol=0)
    rec = day_records([59.9, 60., 60.1], [1, 1, 1], 60)
    assert_array_equal(rec.stop, [60, 60, 60])
    assert_array_equal(rec.cause, [1, 1, 0])


def test_renal_only_lane_fold_identity():
    _torch()
    FoldLock = _api('v8_renal.lanes', 'FoldLock')
    arm_config = _api('v8_renal.ablation', 'arm_config')
    from v7_sota.release import FAMILIES, configurations
    from v7_sota.registry_inputs import FROZEN_WIDTHS, _make_study
    from v7_sota.training import fit_joint
    from v6_pan_optn.contracts import fold_split

    fixtures = {n: (1000*(j+1)+np.arange(30), 30000+1000*j+np.arange(30)) for j, n in enumerate(FAMILIES)}
    fixtures['thoracic90'][0][0] = fixtures['kidney'][0][0]
    fixtures['thoracic90'][1][0] = fixtures['liver'][1][0]
    fixtures['liver'][0][0] = fixtures['living'][0][0]
    lock, tickets = FoldLock.from_edges(fixtures, {n: np.zeros(30, int) for n in fixtures}, 1729, 5)
    assert tickets['kidney'][0][0] == tickets['living'][0][0] == tickets['liver'][0][0]
    assert tickets['kidney'][1][0] == tickets['living'][1][0] == tickets['thoracic90'][1][0]
    rng = np.random.default_rng(399)
    studies = {}
    for name, (g, f) in tickets.items():
        cause = np.where(np.arange(30) % 2, 1, 0) if name != 'recovery' else np.full(30, -1)
        studies[name] = _make_study(name, {'group': g, 'fold': f, 'x': rng.normal(size=(30, FROZEN_WIDTHS[name])).astype('f4'),
                    'lab': np.full((30, 0), np.nan, 'f4'), 'binary': (np.arange(30) % 2)[:, None],
                    'pair': np.full(30, -1), 'time': np.where(cause >= 0, np.where(cause > 0, 20., 400.), np.nan),
                    'cause': cause})
    assert lock.verify(studies, 5)
    _, cfg = configurations()
    for arm in ('ABL_RENAL_ONLY', 'ABL_KIDNEY_FIRST', 'ABL_BALANCED'):
        trial = arm_config(cfg, arm)
        assert lock.verify(studies, 5)
        if arm != 'ABL_RENAL_ONLY':
            continue
        active = {n: studies[n] for n in ('kidney', 'living', 'recovery')}
        trial['torch'].update(hidden=8, cpu_batch=8, logical_steps=2, hsic=0., dcor=0.)
        proper = {n: fold_split(s['fold'], 0, 5)[0] for n, s in studies.items()}
        with pytest.raises(ValueError, match='non-renal'):
            fit_joint(studies, proper, trial, 'cpu', False, 7, 1, None, None, False)
        model, view, receipt = fit_joint(active, {n: proper[n] for n in active}, trial, 'cpu', False, 7, 1, None, None, False)
        assert set(view.studies) == set(active)
        for n in set(studies) - set(active):
            assert receipt['task_unit_draws_this_run'][n] == 0
            grad = model.adapter_d.weight.grad
            assert grad is None or not grad[FAMILIES.index(n)].any()


def test_rss_guard(monkeypatch):
    from v7_sota import release
    guard = _api('v7_sota.release', 'RssGuard')
    measured = 1 << 30
    monkeypatch.setattr(release, '_peak_rss_bytes', lambda: measured)
    check = guard(1.5, interval_seconds=20)
    check(force=True)
    measured = (1 << 30) + (1 << 29) + 4096
    with pytest.raises(MemoryError, match='RSS'):
        check(force=True)


def test_uci_audit_is_audit_only(tmp_path):
    audit = _api('v7_sota.release', 'uci_audit')
    _, cfg = import_module('v7_sota.release').configurations()
    assert audit(tmp_path/'chronic_kidney_disease_full.arff', cfg['uci'])['status'] == 'blocked'
    path = (Path.home()/'research-project'/'data'/'ckd_extract'/'Chronic_Kidney_Disease'/
            'chronic_kidney_disease_full.arff')
    if path.is_file():
        got = audit(path, cfg['uci'])
        assert set(got) == {'n', 'missingness', 'class_balance', 'frozen_v6_baseline'}
        assert got['n'] == 400 and len(got['missingness']) == 24
        assert sum(got['class_balance'].values()) == 400
    wrong = tmp_path/path.name
    wrong.write_text('@relation not_the_canonical_export', encoding='utf-8')
    with pytest.raises(ValueError, match='digest'):
        audit(wrong, cfg['uci'])


def test_no_private_bypass(tmp_path):
    validate = _api('v8_renal.lanes', 'unsynced_path')
    guard = _api('v8_renal.lanes', 'require_primary_families')
    from v7_sota.release import validate_receipt

    repo = tmp_path/'repository'
    repo.mkdir()
    for bad in (repo/'receipt.json', tmp_path/'OneDrive - Lab'/'receipt.json', tmp_path/'some-ONEDRIVE-cache'):
        with pytest.raises(ValueError, match='outside'):
            validate(bad, repo)
    with pytest.raises(ValueError, match='non-renal'):
        guard(('kidney', 'liver'))
    private_audit = {'schema': 'pan-optn-v7', 'stage': 'cpu', 'scope': 'registry-private', 'status': 'completed',
                     'verification': {'run_kind': 'prefit_audit'}, 'cohorts': {}}
    with pytest.raises(ValueError, match='admission-only'):
        validate_receipt(private_audit)
    private_audit.update(status='partial', configuration={'code_sha256': '0'*64, 'analysis_lane': 'renal_only'},
                         cohorts={'liver': {'status': 'measured'}})
    private_audit['verification']['run_kind'] = 'registry_fit'
    with pytest.raises(ValueError, match='cohorts'):
        validate_receipt(private_audit)


def test_unsynced_path_follows_no_symlink(tmp_path):
    validate = _api('v8_renal.lanes', 'unsynced_path')
    target = tmp_path/'ordinary'
    target.mkdir()
    alias = tmp_path/'alias'
    try:
        alias.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, 'winerror', None) != 1314:
            raise
        pytest.skip('Windows symlink privilege is unavailable in the test process')
    with pytest.raises(ValueError, match='link|junction'):
        validate(alias/'receipt.json', tmp_path/'repository')


def test_csc_beats_pooled_on_worst_group():
    _torch()
    csc = _api('v7_sota.registry', 'csc_cqr')
    from v7_sota.sets import cqr, component_max

    rng = np.random.default_rng(7)
    def sample(n):
        counts = rng.integers(2, 9, n)
        g = np.repeat(np.arange(n), counts)
        tail = np.arange(n) % 5 == 0
        offset = np.empty(n)
        for use, cap in ((tail, 2.7), (~tail, .45)):
            m = use.sum()
            offset[use] = rng.permutation(cap*(np.arange(m)+.5)/m)
        visits = np.concatenate([np.linspace(-.07, .07, k) for k in counts])
        return g, 4. + offset[g] + visits, tail[g].astype(float)

    gc, yc, xc = sample(2400)
    gt, yt, xt = sample(2000)
    qc, qt = np.full((len(gc), 2), 4.), np.full((len(gt), 2), 4.)
    ac, at = np.ones(len(gc)), np.ones(len(gt))
    alpha, support = .10, (0., 25.)
    pooled = cqr(qc, yc, gc, ac, qt, at, alpha, support, False).bounds
    out = csc(qc, yc, gc, ac, xc, qt, at, xt, np.tile([0., 0., 0., 1.], 24),
              alpha, support, min_components=30, tier_quantiles=(.5,))

    def worst(bounds):
        miss = (yt < bounds[:, 0]) | (yt > bounds[:, 1])
        return min(np.mean(~component_max(miss[out.tier == j], gt[out.tier == j]).astype(bool))
                   for j in np.unique(out.tier))

    assert worst(out.bounds) >= .90 > worst(pooled)
    factor = np.diff(out.bounds).mean() / np.diff(pooled).mean()
    assert out.width_multiplier == pytest.approx(factor) and np.isfinite(factor)
    assert not out.fallback_tiers
    fallback = csc(qc[:8], yc[:8], gc[:8], ac[:8], xc[:8], qt, at, xt, np.tile([0., 0., 0., 1.], 24),
                   alpha, support, min_components=30, tier_quantiles=(.5,))
    assert set(fallback.fallback_tiers) == {0, 1}
    assert fallback.width_multiplier == 1.


def test_renal_kinetics_use_event_days_and_ignore_unavailable_values():
    add = _api('v7_sota.clocks', 'renal_kinetics')
    event = np.array([1., 2., 3., 8., np.nan, 2., 5., 6.])
    available = np.array([1.5, 2., 4., 10., 6., 3., 4., 7.])
    scr = np.array([1., 1.4, 1.6, 7., 8., np.nan, 4., np.nan])
    trough = np.array([5., np.nan, 7., 9., 9., np.nan, 8., np.nan])
    got = add(event, available, scr, trough, 10., trough_decay_days=30.)
    logv = np.diff(np.log1p([1.,1.4,1.6]))
    expected = (logv[-1], logv[-1]-logv[0], 1., np.average([5.,7.], weights=np.exp(-np.array([9.,7.])/30.)))
    assert_allclose(got, expected, atol=1e-14)
    perm = [7,1,0,4,3,2,6,5]
    assert_array_equal(add(event[perm],available[perm],scr[perm],trough[perm],10.,trough_decay_days=30.), got)


def test_structural_nephron_proxy_respects_guards_and_mate_slots():
    from v7_sota.registry_inputs import _make_study, admitted_blocks

    case = np.full((4,28), np.nan, 'f4')
    case[:,[0,6,9,10,12,15,17]] = [45.,15.,3.,7.,47.,1.9,20.]
    s = _make_study('kidney', {'x':case})
    s['donor_mass_kg'] = np.array([75.,75.,75.,75.])
    s['recipient'][:,7] = [0.,0.,1.,0.]
    s['recipient'][3,0] = 16.
    s['donor'][:,4] = 1.
    s['compat'][1,0] = 25.
    baseline = admitted_blocks('kidney',s,physiology=True)
    renal = admitted_blocks('kidney',s,physiology=True,nephron=True)
    assert renal['residual_donor'].shape[1] == baseline['residual_donor'].shape[1]+1
    assert renal['residual_compat'].shape[1] == baseline['residual_compat'].shape[1]+3
    assert_array_equal(renal['residual_donor'][0],renal['residual_donor'][1])
    assert_allclose(renal['residual_donor'][:2,-1], np.log(75.)-np.log1p(10.),atol=1e-6)
    assert np.all(renal['residual_compat'][1,-3:-1] > renal['residual_compat'][0,-3:-1])
    assert np.isnan(renal['residual_compat'][[2,3],-1]).all()
    s['residual_donor'][1,1] = np.nan
    assert np.isnan(admitted_blocks('kidney',s,physiology=True,nephron=True)['residual_donor'][1,-1])


def test_renal_trial_screen_never_reads_calibration_or_other_organs():
    _torch()
    select = _api('v7_sota.registry', '_select_renal_trials')
    Trial = _api('v7_sota.registry','TrialRecord')
    from v7_sota.release import configurations
    _, cfg = configurations()
    stages = {'A0':'wide_linear','A1':'full','A2':'physiology','A3':'sota_tabm'}
    opts = dict(cfg['registry'], selection_variants=['sota_tabm','physiology'],
                ablation_stages=stages, ablation_arm='ABL_RENAL_ONLY')
    records = {}
    for j,name in enumerate(stages.values()):
        for f in ('kidney','living','recovery'):
            select_metric = .1-j*.01 if f=='recovery' else .1-j*.02
            metrics = {'proper_rows':10,'validation_rows':4,'binary_briers':{'1':select_metric},
                       'ipcw_risk':{'365':{'hajek_brier':select_metric}}}
            # A3 has best cause-1 Brier but is worse on the complete competing-risk distribution.
            loss = np.repeat(.25 + (j==3)*.10,4)
            records[0,'selection','ABL_RENAL_ONLY',name,f] = Trial(metrics, np.arange(4),loss)
    records[0,'calibration','ABL_RENAL_ONLY','sota_tabm','kidney'] = Trial({},None,None)
    records[0,'selection','ABL_RENAL_ONLY','sota_tabm','liver'] = Trial({},None,None)
    name,note = select(records,opts)
    assert name=='physiology' and note['multinomial_screen']['A3']['eligible'] is False
    del records[0,'selection','ABL_RENAL_ONLY','physiology','living']
    assert select(records,opts)[1]['selection_status']=='insufficient_primary_support'


def test_cni_renal_composite_retains_death_and_unresolved_ties():
    target = _api('v7_sota.causal', 'cni_renal_categories')
    observed, composite = target([0, 1, 2, 3, 4, -1])
    assert_array_equal(observed, [0,1,1,2,3,-1])
    assert_allclose(composite, [0.,1.,1.,1.,1.,np.nan], equal_nan=True)


def test_public_renal_gate_manifest_is_fail_closed():
    make = _api('v7_sota.release','renal_public_gates')
    from v7_sota.release import verify_frozen
    out = {'configuration': {'analysis_lane':'icmr_kidney'}, 'status':'partial',
           'verification':verify_frozen(), 'cohorts':{'Gut':{'status':'measured'},'UAE':{'status':'blocked'}}}
    with pytest.raises(ValueError, match='kidney'):
        make(out)
    del out['cohorts']['Gut']
    gates = make(out)
    assert gates['G_FROZEN']['pass'] is True and gates['G_UAE_BRIER_NONINF']['pass'] is None
    assert not all(z['pass'] is True for z in gates.values())


def test_nephron_falsification_stays_within_era_and_component():
    check = _api('v7_sota.sensitivity','nephron_falsification')
    g = np.repeat(np.arange(60),2)
    era = g >= 30
    x = (g % 30 - 15)/6.
    y = .1*x + np.tile([-.002,.002],60)
    report = check(x,y,np.ones(len(y)),g,era,min_components=20,n_boot=99,seed=314)
    assert report['status']=='measured' and report['same_direction_by_era'] is True
    assert_allclose([r['coefficient'] for r in report['eras'].values()],[.1,.1],atol=1e-15)
    assert check(x[:30],y[:30],np.ones(30),g[:30],era[:30],min_components=20,n_boot=99,seed=314)['status']=='blocked'


def test_public_promotion_writes_the_validated_byte_snapshot(tmp_path,monkeypatch):
    import importlib.util
    import json

    path = IMPL.parent/'06_Experiments'/'Unified'/'v7_a100'/'v7_publish.py'
    spec = importlib.util.spec_from_file_location('renal_publish_fixture',path)
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    from v8_renal.lanes import BLOCKED_PUBLIC, KIDNEY_PUBLIC
    repo = tmp_path/'project'
    repo.mkdir()
    (repo/'protocol.json').write_text('{}',encoding='utf-8')
    stage = tmp_path/'results_cpu_v8_kidney.json'
    cfg = {'analysis_lane':'icmr_kidney','protocol_sha256':publisher.sha256(repo/'protocol.json'),'code_sha256':'0'*64}
    value = {'scope':'public','stage':'cpu','schema':'pan-optn-v7','status':'completed','configuration':cfg,
             'verification':{'run_kind':'public_benchmark','registry':'not run'},
             'cohorts':{**{n:{'status':'measured','source_sha256':'1'*64} for n in KIDNEY_PUBLIC},
                        **{n:{'status':'blocked','code':'unverified_grouping'} for n in BLOCKED_PUBLIC}}}
    original = json.dumps(value).encode()
    stage.write_bytes(original)
    monkeypatch.setattr(publisher,'HERE',repo)
    monkeypatch.setattr(publisher,'ROOT',repo)
    monkeypatch.setattr(publisher,'fingerprint',lambda:'0'*64)
    monkeypatch.setattr(publisher,'renal_public_gates',lambda _: {'fixture':{'pass':True}})

    def render(checked,dest):
        stage.write_bytes(json.dumps(dict(value,synthetic_replacement=True)).encode())
        return len(KIDNEY_PUBLIC)

    monkeypatch.setattr(publisher,'publish_renal',render)
    monkeypatch.setattr(sys,'argv',['v7_publish.py','--public',str(stage),'--promote'])
    publisher.main()
    target = repo/'v8_publication'/stage.name
    assert target.read_bytes()==original and target.read_bytes()!=stage.read_bytes()


def test_registry_development_cqr_calibrates_one_lab_at_a_time(monkeypatch):
    _torch()
    from v7_sota import registry as R
    from v7_sota.registry_inputs import _make_study
    from v7_sota.release import configurations

    legacy,cfg = configurations()
    cfg['registry'].update(inner_variants=['full'],selection_variants=[],min_scored_for_strata=2)
    cfg['torch']['inner_steps'] = 1
    n = 32
    y = np.column_stack((np.linspace(.7,1.8,n),np.linspace(1.1,2.2,n)))
    study = _make_study('kidney',{'x':np.ones((n,28),'f4'),'fold':np.arange(n)%5,'group':np.arange(n),
        'time':np.full(n,np.nan),'cause':np.full(n,-1),'lab':y,'binary':np.zeros((n,1),int)})

    def fitted(*args,**kwargs):
        return None,None,{'successful_steps':1}

    def predicted(model,inputs,name,rows,*args):
        q = np.broadcast_to(np.log1p([.5,1.2,2.5]),(len(rows),2,3)).copy()
        return {'quantiles':q,'mean':np.expm1(q[:,:,1]),'binary':np.full((len(rows),1),.5)}

    monkeypatch.setattr(R,'fit_joint',fitted)
    monkeypatch.setattr(R,'predict',predicted)
    _, picked = R._fit_variation({'kidney':study},{'kidney':np.arange(12)},{'kidney':np.arange(12,n)},
                                 cfg,legacy,12,'cpu',False)
    assert set(picked)=={('kidney',0),('kidney',1)}


def test_registry_kernel_rejects_synced_checkpoints_before_fit():
    _torch()
    from v7_sota.registry import registry_studies
    from v7_sota.release import configurations
    from v8_renal.ablation import arm_config

    legacy,cfg = configurations()
    with pytest.raises(ValueError,match='outside'):
        registry_studies({},legacy,arm_config(cfg,'ABL_RENAL_ONLY'),IMPL.parent,{}, {},'cpu',False,[1729])

def test_rate_offset_is_screened_log_rate_residual_and_chunks_match():
    """A rate offset shifts only the spline log-rate; mate cancellation keeps its donor gap at 0."""
    torch = _torch()
    from v7_sota.network import OrganNet

    torch.manual_seed(7)
    days = [0, 30, 90, 365, 1825]
    architecture = {'kind': 'linear', 'spline_knots': [0, 30, 90, 365, 1825], 'spline_bin_edges': days}
    model = OrganNet((4, 4, 4), 1, 1, 8, len(days)-1, [2], .1,
                     architecture=architecture, family_widths=[(0, 0, 0)]).double()
    batch = {k: torch.randn(2, 4, dtype=torch.float64) for k in ('donor', 'recipient', 'compat')}
    batch['donor'][1] = batch['donor'][0]  # same canonical donor -> bit-for-bit mate cancellation
    batch.update(task=torch.zeros(2, dtype=torch.long), history=torch.empty(2, 0, 1, dtype=torch.float64),
                 days=torch.empty(2, 0, dtype=torch.float64), present=torch.empty(2, 0, dtype=torch.bool))
    base = model(batch)
    shared = torch.zeros(1, model.bins, model.n_causes, dtype=torch.float64)
    shared[0] = 0.25
    offset = shared.expand(2, -1, -1)
    shifted = model(batch, rate_offset=offset)
    assert shifted['log_rates'].shape == base['log_rates'].shape == offset.shape
    assert torch.equal(shifted['log_rates'], base['log_rates'] + offset)
    # residual screen cannot ride through gates: the donor block is untouched by the offset.
    assert torch.equal(base['blocks'][0], shifted['blocks'][0])
    with pytest.raises(ValueError, match='rate_offset'):
        model(batch, rate_offset=torch.zeros(2, 3, dtype=torch.float64))


@pytest.mark.parametrize('member_axis', [1, 4])
def test_rate_offset_member_axis_is_not_the_batch_axis(member_axis):
    torch = _torch()
    from v7_sota.network import OrganNet, _daily_logits_from_log_rates
    from v7_sota.training import predict, predict_chunks

    torch.manual_seed(271)
    days = [0, 30, 90, 365, 1825]
    architecture = {'kind': 'linear', 'wide': True, 'rezero': True, 'members': 4,
                    'spline_knots': days, 'spline_bin_edges': days}
    model = OrganNet((4, 4, 4), 1, 1, 8, 4, [2], .1,
                     architecture=architecture, family_widths=[(0, 0, 0)]).double()
    n = 5
    batch = {key: torch.randn(n, 4, dtype=torch.float64) for key in ('donor', 'recipient', 'compat')}
    batch['donor'][1] = batch['donor'][0]
    batch.update(task=torch.zeros(n, dtype=torch.long), history=torch.empty(n, 0, 1, dtype=torch.float64),
                 days=torch.empty(n, 0, dtype=torch.float64), present=torch.empty(n, 0, dtype=torch.bool))
    offset = torch.arange(n*member_axis*4*2, dtype=torch.float64).reshape(n, member_axis, 4, 2) / 137.

    with torch.no_grad():
        model.interaction_gate.fill_(.125)
        for weights in model.wide_coeff:
            weights.normal_(std=.25)
        base = model(batch)
        shifted = model(batch, rate_offset=offset)
    assert shifted['log_rates'].shape == (n, 4, 2)
    assert torch.equal(shifted['log_rates'], base['log_rates'] + offset.mean(1))
    d, _, _, b = base['blocks']
    raw = d[:, None] + (base['member_recipient'] + base['member_compat'] + b[:, None])
    expected = _daily_logits_from_log_rates(raw + offset, torch.ones((n, 1, 1, 2), dtype=torch.bool))
    assert shifted['member_logits'].shape == (n, 4, 4, 3)
    assert torch.equal(shifted['member_logits'], expected)
    assert torch.equal(shifted['blocks'][0], d)
    assert (d[0] - d[1]).abs().max().item() == 0.0
    with pytest.raises(ValueError, match='rate_offset'):
        model(batch, rate_offset=offset[:1])

    class Inputs:
        knots = days
        offset = {'kidney': 0}

        def get(self, rows, _training):
            return {k: v[rows] for k, v in batch.items()}

    rows = np.arange(n)
    kwargs = {'rate_offset': offset}
    full = predict(model, Inputs(), 'kidney', rows, n, False, **kwargs)
    parts = list(predict_chunks(model, Inputs(), 'kidney', rows, 2, False, **kwargs))
    for key in full:
        assert_array_equal(full[key], np.concatenate([part[key] for part in parts]))
    assert_array_equal(full['member_eta'], expected[..., 1:].float().numpy())


def test_predict_chunks_concatenates_to_full_predict():
    torch = _torch()
    from v7_sota.training import predict, predict_chunks

    torch.manual_seed(11)
    from v7_sota.network import OrganNet

    days = [0, 30, 90, 365, 1825]
    architecture = {'kind': 'linear', 'spline_knots': [0, 30, 90, 365, 1825], 'spline_bin_edges': days}
    from v7_sota.training import FAMILIES

    active = [2, 2, 2, 2, 1, 0]
    model = OrganNet((4, 4, 4), 3, len(FAMILIES), 8, len(days)-1, active, .1,
                     architecture=architecture, family_widths=[(0, 0, 0)]*len(FAMILIES)).double()

    class Tiny:
        knots = days

        def __init__(self):
            self.offset = {'a': 0}
            r = np.random.default_rng(3)
            self.rows = {k: r.normal(size=(10, 4)) for k in ('donor', 'recipient', 'compat')}
            self.history = torch.empty(10, 0, 1, dtype=torch.float64)
            self.days = torch.empty(10, 0, dtype=torch.float64)
            self.present = torch.empty(10, 0, dtype=torch.bool)

        def get(self, rows, _training):
            n = len(rows)
            return {'donor': torch.as_tensor(self.rows['donor'][rows]),
                    'recipient': torch.as_tensor(self.rows['recipient'][rows]),
                    'compat': torch.as_tensor(self.rows['compat'][rows]),
                    'task': torch.zeros(n, dtype=torch.long), 'history': self.history[rows],
                    'days': self.days[rows], 'present': self.present[rows]}
    tiny = Tiny()
    tiny.offset = {name: 0 for name in FAMILIES}
    rows = np.arange(10)
    name = FAMILIES[0]
    full = predict(model, tiny, name, rows, 4, False)
    streamed = list(predict_chunks(model, tiny, name, rows, 3, False))
    joined = {k: np.concatenate([part[k] for part in streamed]) for k in streamed[0]}
    assert set(joined) == set(full)
    for key in full:
        assert_allclose(joined[key], full[key], rtol=0, atol=0)
    assert len(streamed) == 4
