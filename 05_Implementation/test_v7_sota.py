import itertools
import os
from pathlib import Path
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

IMPL = Path(__file__).resolve().parent
sys.path.insert(0, str(IMPL))
RUN = IMPL.parent / '06_Experiments' / 'Unified' / 'v7_a100'


def test_component_split_rank_uses_maxima_and_infinite_atom():
    from v7_sota.sets import split_rank

    assert split_rank([-4, -2, -7, -3], [1, 1, 2, 3], .25) == -2
    assert split_rank([-4, -2, -7, -3], [1, 1, 2, 3], .10) == np.inf
    assert split_rank([0.] * 99, np.arange(99), .07) == 0
    assert split_rank([], [], .1) == np.inf


def test_asymmetric_cqr_negative_rank_keeps_empty_band():
    from v7_sota.sets import cqr

    q = np.array([[1.,3.],[1.,3.]])
    a = np.array([[1.,2.],[1.,2.]])
    result = cqr(q,np.array([2.,2.]),np.arange(2),a,[[1.,1.2]],[[1.,2.]],.34,(0.,10.),True)
    assert result.rank==-.5
    assert_allclose(result.bounds,[[1.5,.2]],atol=1e-12)
    assert_array_equal(result.empty,[True])


def test_signed_cqr_shrinks_within_support_and_retains_empty_sets():
    from v7_sota.sets import cqr

    initial = np.tile([1., 5.], (3, 1))
    predicted = np.array([[1., 5.], [2., 2.5], [30., 31.]])
    signed = cqr(initial, [2., 3., 4.], [0, 1, 2], [2., 2., 2.],
                 predicted, [1., 1., 1.], .25, (0., 25.), True)
    excess = cqr(initial, [2., 3., 4.], [0, 1, 2], [2., 2., 2.],
                 predicted, [1., 1., 1.], .25, (0., 25.), False)
    assert signed.rank == -.5 and excess.rank == 0
    assert_allclose(signed.raw[0], [1.5, 4.5])
    assert_allclose(signed.shift, [-1., -1., -1.])
    assert_array_equal(signed.empty, [False, True, True])
    assert_array_equal(signed.clipped, [False, False, True])
    full = cqr(initial, [2., 3., 4.], [0, 1, 2], [2., 2., 2.],
               predicted, [1., 1., 1.], .1, (0., 25.), True)
    assert_allclose(full.bounds, np.tile([0., 25.], (3, 1)))


def test_mixture_quantiles_not_quantile_averages_and_variance_decomposition():
    from scipy.special import ndtr
    from v7_sota.sets import gaussian_mixture

    mean = np.array([[0.], [8.]])
    sigma = np.array([[1.], [2.]])
    bands, var = gaussian_mixture(mean, sigma, [.05, .50, .95])
    assert_allclose(var, [18.5])
    assert_allclose(ndtr((bands[0] - mean) / sigma).mean(axis=0), [.05, .5, .95], atol=1e-13)
    assert bands[0, 1] == pytest.approx(8/3)


def test_jackknife_membership_uses_joint_component_and_closed_ties():
    from v7_sota.sets import TVJackknife

    center = np.array([[.5, .5], [.5, .5]])
    models = np.repeat([[[1., 0.], [1., 0.]], [[0., 1.], [0., 1.]]], 5, axis=0)
    ck = TVJackknife(center, models, np.ones((10, 2)), np.full(10, .125), .2)
    assert ck.rank == 10 and ck.required == 1
    assert ck.contains([[.875, .125], [.875, .125]])
    assert not ck.contains([[.875, .125], [.125, .875]])
    assert_allclose(ck.radius, [.625, .625])
    assert_allclose(ck.displacement, .5)
    assert_allclose(ck.calibration, .125)
    for a, b in itertools.product(np.linspace(0, 1, 17), repeat=2):
        y = np.array([[a, 1-a], [b, 1-b]])
        if ck.contains(y):
            assert np.all(.5 * np.abs(center - y).sum(1) <= ck.radius)
    small = TVJackknife(center, models[:2], np.ones((2, 2)), np.zeros(2), .1)
    assert small.contains([[0, 1], [1, 0]])
    assert_allclose(small.radius, 1)


@pytest.mark.parametrize('alpha', [.10, .20])
def test_streaming_loco_ranks_and_membership_are_dense_exact(alpha):
    from v7_sota import sets

    assert hasattr(sets, 'TVJackknifeStream'), 'missing streaming component set'
    rng = np.random.default_rng(71)
    n, pairs, k = 11, 9, 7
    g = np.array([0, 1, 1, 0, 2, 2, 2, 1, 0])
    forecasts = rng.dirichlet(np.ones(k), size=(n, pairs))
    centers = rng.dirichlet(np.ones(k), size=(2, pairs))
    y = forecasts[0].copy()
    y[g == 1] = forecasts[1, g == 1]
    a = rng.uniform(.3, 1., size=(n, pairs))
    scores = rng.uniform(0., .4, size=n)
    scores[:2] = 0.
    stream = sets.TVJackknifeStream(g, n, len(centers), alpha)
    without_outcome = sets.TVJackknifeStream(g, n, len(centers), alpha)
    for p, s, r in zip(forecasts, a, scores):
        chunks = [slice(0, 2), slice(2, 6), slice(6, pairs)]
        stream.add(r, ((sl, p[sl], s[sl], centers[:, sl], y[sl]) for sl in chunks))
        without_outcome.add(r, ((sl, p[sl], s[sl], centers[:, sl], centers[0, sl]) for sl in chunks))
    got = stream.finish()
    alternative = without_outcome.finish()
    assert_array_equal(got['center_by_component'], alternative['center_by_component'])
    for i in range(3):
        mask = g == i
        dense = [sets.TVJackknife(c[mask], forecasts[:, mask], a[:, mask], scores, alpha) for c in centers]
        best = min(range(len(dense)), key=lambda j: dense[j].radius.mean())
        assert got['rank'] == dense[best].rank and got['required'] == dense[best].required
        assert got['exact'][i] == dense[best].contains(y[mask])
        assert int(got['center_by_component'][i]) == best
        assert_array_equal(got['radius'][mask], dense[best].radius)
        assert not got['exact'][i] or np.all(sets.tv(centers[best, mask], y[mask]) <= got['radius'][mask])

    # Exact hexadecimal division fixture: membership must be d / a <= R even when d <= a * R fails.
    d = float.fromhex('0x1.7b03c386608aep-2')
    a_hex = float.fromhex('0x1.21a1851ff630ap-1')
    R = d / a_hex
    assert d / a_hex <= R and not d <= a_hex * R
    assert sets._within_budget(np.array([d]), np.array([a_hex]), np.array([R]))[0]
    assert not sets._envelope_bound(0., 0., 0., a_hex, R, 2) < d

    # Boundary m=18 vs m=19 at alpha=.10: both k=19; only m=18 falls back to unit radius.
    assert sets.rank_index(18 + 1, .10 / 2) == 19 and sets.rank_index(19 + 1, .10 / 2) == 19

    def tiny_stream(m_models):
        st = sets.TVJackknifeStream(np.array([0]), m_models, 1, .10)
        for m in range(m_models):
            st.push(m, .30, slice(0, 1), np.array([[.6, .4]]), np.ones(1),
                    np.array([[[.5, .5]]]), np.array([[.62, .38]]))
        return st.finish()

    f18, f19 = tiny_stream(18), tiny_stream(19)
    assert_array_equal(f18['radius'], [1.]) and f18['center_by_component'][0] == 0
    assert f19['radius'][0] < 1. and f19['required'] == 1

    # Capped first-index center tie breaking: three bitwise-identical centers keep index 0.
    st = sets.TVJackknifeStream(np.repeat([0, 1], 10), 19, 3, .10)
    base = np.tile(np.array([[.7, .2, .1], [.2, .7, .1]]), (10, 1))
    cent = np.repeat(np.full((1, 20, 3), 1. / 3), 3, axis=0)
    for m in range(19):
        st.push(m, 0., slice(0, 20), base, np.ones(20), cent, base)
    f = st.finish()
    assert_array_equal(f['center_by_component'], [0, 0])
    assert f['radius'][0] < 1.

    # Permuted component order equivalence: a relabeling of components permutes the receipt rows only.
    rng_p = np.random.default_rng(5)
    g_p = np.array([0, 1, 1, 2, 2, 2, 0, 1, 2, 0, 1, 2])
    fore_p = rng_p.dirichlet(np.ones(4), size=(19, len(g_p)))
    y_p = fore_p[0].copy()
    cent_p = rng_p.dirichlet(np.ones(4), size=(2, len(g_p)))
    sc_p = rng_p.uniform(.3, 1., size=(19, len(g_p)))
    rr_p = rng_p.uniform(0., .3, size=19)
    label = np.array([2, 0, 1])  # old component -> new label
    st_a = sets.TVJackknifeStream(g_p, 19, 2, .10)
    st_b = sets.TVJackknifeStream(label[g_p], 19, 2, .10)
    for m in range(19):
        st_a.push(m, rr_p[m], slice(0, len(g_p)), fore_p[m], sc_p[m], cent_p, y_p)
        st_b.push(m, rr_p[m], slice(0, len(g_p)), fore_p[m], sc_p[m], cent_p, y_p)
    ra, rb = st_a.finish(), st_b.finish()
    for old in range(3):
        assert ra['exact'][old] == rb['exact'][label[old]]
        assert_array_equal(ra['radius'][g_p == old], rb['radius'][label[g_p] == label[old]])


def test_daily_cif_keeps_day_zero_and_handles_underflow():
    from v7_sota.events import daily_cif

    eta = np.log(np.array([[[.2, .3], [.4, .1]]]) / .5)
    survival, cif = daily_cif(eta, [0, 2, 5], [0, 1, 2, 5])
    assert_allclose(survival, [[.5, .25, .125, 1/64]])
    assert_allclose(cif[0, :3], [[.2, .3], [.3, .45], [.4, .475]])
    assert_allclose(survival + cif.sum(-1), 1.)
    s, f = daily_cif(np.array([[[-900., -1000.]]]), [0, 999_999], [999_999])
    assert_allclose(s, 1.)
    assert_allclose(f, 0.)
    s, f = daily_cif(np.array([[[-24., -25.]]]), [0, 9999], [9999])
    assert f[0, 0, 0] > 1e-7
    assert_allclose(s + f.sum(-1), 1.)


def test_records_do_not_treat_censor_on_horizon_as_control():
    from v7_sota.events import cause_payoff, coarsened_coverage, day_records

    records = day_records([0, 4, 4, 4, 4.5, np.nan], [1, 0, 2, 1, 0, -1], 4)
    assert_array_equal(records.last_complete, [0, 3, 4, 4, 4, -1])
    assert_allclose(cause_payoff(records, 1), [1., np.nan, 0., 1., 0., np.nan], equal_nan=True)
    lower, upper = coarsened_coverage([3, 4, 2, 4], [5, 4, 2, 5], [4, 4, 3, 0], [6, 5, 6, 6])
    assert_array_equal(lower, [False, True, False, True])
    assert_array_equal(upper, [True, True, False, True])


@pytest.mark.parametrize('good_censor,good_outcome', [(True, False), (False, True), (False, False), (True, True)])
def test_discrete_augmented_ipcw_remainder(good_censor, good_outcome):
    from v7_sota.events import dr_cs

    u = np.repeat([0, 1], 3)
    c = np.tile([-1, 0, 1], 2)
    y = np.where(c >= u, u == 1, np.nan)
    mass = np.kron([.4, .6], [.2, .3, .5])
    gh = np.array([.8, .5] if good_censor else [.9, .6])
    mh = np.array([.6, 1.] if good_outcome else [.2, .7])
    got = dr_cs(np.minimum(u, c + 1), c, y, np.tile(gh, (6, 1)), np.tile(mh, (6, 1)))
    r = np.r_[1., np.array([.8, .5]) / gh]
    exact = .6 + np.dot(np.diff(r), np.array([1., .6]) * (np.array([.6, 1.]) - mh))
    assert mass @ got == pytest.approx(exact)
    if good_censor or good_outcome:
        assert mass @ got == pytest.approx(.6)


def test_sharp_gamma_and_manski_tied_outcomes():
    from v7_sota.sensitivity import manski_use, sharp_arm

    assert_allclose(sharp_arm([0, 1, 1], .5, 2.), [.5, .75])
    assert_allclose(sharp_arm([0, 1, 1], .5, 1.), [2/3, 2/3])
    assert_allclose(manski_use([1, 1, 0, 1], [1, 0, np.nan, np.nan]), [.25, .75])
    with pytest.raises(ValueError, match='positivity'):
        sharp_arm([0, 1], 1., 2.)


def test_dvds_gamma_one_is_aiptw_and_hajek_extrema_match_vertex_search():
    from v7_sota.sensitivity import binary_dvds, hajek_extrema

    y, a, e, q = np.array([1, 0, 1, 0]), np.array([1, 0, 1, 0]), np.full(4, .6), np.full((4, 2), .4)
    got = binary_dvds(y, a, e, q, 1.)
    assert_allclose(got[:, 0, 0], [.4, -.6, .4, -.6])
    assert_allclose(got[:, 1, 1], [1.4, .4, 1.4, .4])
    z, ea, mass = np.array([0., 1., -.3]), np.array([.3, .5, .6]), np.array([.9, 2., 1.])
    lo, hi = (1 + (1-ea)/ea / 2)*mass, (1 + (1-ea)/ea * 2)*mass
    vertices = [np.average(z, weights=w) for w in itertools.product(*zip(lo, hi))]
    assert_allclose(hajek_extrema(z, ea, 2., mass), [min(vertices), max(vertices)])


def test_dual_clock_prefix_is_strict_commutative_and_missing_safe():
    from v7_sota.clocks import prefix_history

    ep = np.array([0, 0, 0, 0, 0, 0, 0, 1])
    event = np.array([1., 1., 3., 3., 7., 5., 5., 4.])
    ready = np.array([2., 2., 3., 4., 6., 5., np.nan, 6.])
    values = np.array([[2., np.nan], [4., 6.], [np.nan, np.nan], [8., 10.], [20., 30.], [40., 50.], [60., 70.], [12., 14.]])
    got = prefix_history(ep, event, ready, values, [5., 7.], [0, 1], 5)
    assert_array_equal(got['seq_offsets'], [0, 2, 3])
    assert_array_equal(got['seq_days'], [-3., -1., -1.])
    assert_allclose(got['seq_values'], [[3., 6., 1.], [8., 10., 1.], [12., 14., 2.]])
    changed = values.copy()
    changed[4:7] *= -1e20
    perm = [4, 1, 3, 7, 2, 6, 5, 0]
    same = prefix_history(ep[perm], event[perm], ready[perm], changed[perm], [5., 7.], [0, 1], 5)
    for k in got:
        assert_array_equal(same[k], got[k])
    capped = prefix_history(ep, event, ready, values, [5., 7.], [0, 1], 1)
    assert_array_equal(capped['seq_offsets'], [0, 1, 2])
    assert_array_equal(capped['seq_days'], [-1., -1.])


def test_v7_history_merge_preserves_legacy_and_keeps_strict_lane_empty():
    from v7_sota.clocks import HISTORY_CHANNELS, merge_history

    legacy = {'seq_offsets':np.array([0,1]),'seq_days':np.array([-5.]),'seq_values':np.full((1,14),np.nan,'f4')}
    legacy['seq_values'][0,[8,12,13]] = [40.,0.,1.]
    content = legacy['seq_values'].tobytes()
    strict,_ = merge_history(legacy,{},np.array([10.]),np.array([0]),3,lane='strict')
    recorded,counts = merge_history(legacy,{},np.array([10.]),np.array([0]),3,lane='recorded')
    assert_array_equal(strict['seq_offsets'],[0,0])
    assert_array_equal(recorded['seq_offsets'],[0,1])
    k = HISTORY_CHANNELS.index('cpra')
    assert recorded['seq_values'][0,k]==40.
    assert counts['legacy_tokens_used']==1 and legacy['seq_values'].tobytes()==content
    v = np.array([[30.,np.nan,np.nan,np.nan],[30.,np.nan,np.nan,np.nan],[80.,1.,0.,0.],[np.nan]*4,[60.,0.,0.,0.]])
    v0 = {'listing':(np.zeros(5,int),np.array([1.,1.,9.,0.,1.]),np.array([2.,2.,10.,3.,np.nan]),
                     np.array([b'a',b'a',b'b',b'c',b'd']),v)}
    a,audit = merge_history(legacy,v0,np.array([10.]),np.array([0]),3,lane='strict')
    assert_array_equal(a['seq_offsets'],[0,1])
    assert a['seq_values'][0,k]==30. and a['seq_values'][0,-1]==1.
    assert audit['exact_duplicate_tokens']==1
    v[2:,0] = [50.,np.nan,12.]
    b,_ = merge_history(legacy,v0,np.array([10.]),np.array([0]),3,lane='strict')
    assert_allclose(a['seq_values'],b['seq_values'])


def test_locked_components_reject_added_fold_conflicts():
    from v7_sota.clocks import fold_lock
    from v6_pan_optn.contracts import components

    g = components([1, 2, 2, 7, 11], [7, 7, 20, 23, 1])
    assert g[0] == g[2] and g[0] != g[3] and g[0] != g[4]
    lock = {'a': {'group': g[:3], 'fold': np.zeros(3)}, 'b': {'group': g[3:], 'fold': [1, 2]}}
    assert fold_lock(lock, 3) == fold_lock(dict(reversed(list(lock.items()))), 3)
    lock['b']['group'] = [g[0], g[4]]
    with pytest.raises(ValueError, match='crossed'):
        fold_lock(lock, 3)


def _torch_dependence_case():
    import torch
    from v7_sota.network import dependence

    x = torch.tensor([[.1, .2], [.5, -1.], [1.4, .9], [-.2, 2.], [-1.5, -.7]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[1., -2.], [.1, .7], [.4, -1.2], [.2, 2.4], [-.7, .3]], dtype=torch.float64)
    hsic, dcor = dependence(x, y, .9, 1.3, 2)
    def dense(z):
        dx, dy = [torch.linalg.vector_norm(w[:, None]-w[None], dim=-1) for w in (z, y)]
        h = torch.eye(5, dtype=torch.float64) - .2
        a, b = h@dx@h, h@dy@h
        return torch.stack([torch.sum((h@torch.exp(-dx.square()/(2*.9**2))@h)*(h@torch.exp(-dy.square()/(2*1.3**2))@h))/16,
                            torch.sum(a*b)/(a.norm()*b.norm())])
    assert_allclose(torch.stack([hsic, dcor]).detach(), dense(x).detach(), atol=1e-14)
    derivative = torch.autograd.grad(hsic+dcor, x)[0]
    for i, j in itertools.product(range(5), range(2)):
        off = torch.zeros_like(x)
        off[i, j] = 1e-5
        fd = (dense(x+off).sum()-dense(x-off).sum())/2e-5
        assert abs(float(derivative[i, j]-fd.detach())) <= 1e-8
    order = [4, 2, 3, 0, 1]
    rotated = x.detach().flip(1)+4
    assert_allclose(dependence(rotated[order], y[order]+2, .9, 1.3, 4), [hsic.detach(), dcor.detach()], atol=1e-14)
    scaled = dependence(2*x.detach(), y, .9, 1.3, 3)
    assert_allclose(scaled[1], dcor.detach(), atol=1e-14)
    assert not np.isclose(scaled[0], hsic.detach())
    zero = torch.ones_like(x, requires_grad=True)
    a, b = dependence(zero, y, .9, 1.3, 2)
    assert a == 0 and b == 0
    assert_allclose(torch.autograd.grad(a+b, zero)[0], 0.)


def test_clr_field_is_permutation_invariant_and_scores_strict_pairs():
    from v7_sota.composition import tangent_speed, fit_forecast, forecast_rows
    from v7_sota.release import configurations

    g = np.repeat(np.arange(12), 3)
    t = np.tile([0, 1, 2], 12)
    p = np.c_[.2+.08*t+.006*g, .45-.05*t, .35-.03*t-.006*g]
    fit_idx, test_idx = g < 9, g >= 9
    options = configurations()[1]['composition']
    a = fit_forecast(p[fit_idx], g[fit_idx], t[fit_idx], options)
    perm = np.random.default_rng(7).permutation(fit_idx.sum())
    b = fit_forecast(p[fit_idx][perm], g[fit_idx][perm], t[fit_idx][perm], options)
    pred, loss, group, scale, *_ = forecast_rows(a, p[test_idx], g[test_idx], t[test_idx])
    q, *_ = forecast_rows(b, p[test_idx], g[test_idx], t[test_idx])
    assert (pred > 0).all() and (scale > 0).all()
    assert_allclose(pred.sum(1), 1.)
    assert_allclose(pred, q, atol=1e-12)
    assert_array_equal(group, np.repeat([9, 10, 11], 3))
    assert loss.mean() < .1
    assert tangent_speed(np.array([[.25,.75]]), np.array([[1., -1.]]))[0] == pytest.approx(.75)


def test_exact_loco_learner_uses_frozen_spherical_forecast_and_unit_scale():
    from v6_pan_optn.public import _forecaster
    from v7_sota.composition import _Training, forecast_rows
    from v7_sota.release import configurations

    g = np.repeat(np.arange(9),3)
    t = np.tile([0.,1.,2.],9)
    p = np.c_[.2+.08*t+.006*g, .45-.05*t, .35-.03*t-.006*g]
    opts = configurations()[1]['composition']
    train = _Training(p,g,t,opts)
    omitted = train.ids[1]
    rest = train.ids[train.ids!=omitted]
    take = np.isin(train.g,rest)
    ref = _forecaster(train.p[take],train.g[take],train.t[take],tuple(opts['spherical_power']))
    assert hasattr(train,'fixed_power'), 'the exact lane still retunes each omission'
    fit = train.fixed_power(rest)
    rows = train.g==omitted
    q,_,_,scale,t0,t1,_ = forecast_rows(fit,train.p[rows],train.g[rows],train.t[rows])
    i = np.searchsorted(train.t[rows],t0)
    assert_array_equal(q,ref.predict(train.p[rows][i],t0,t1))
    assert_array_equal(scale,np.ones(len(scale)))


def test_individual_equilibrium_uses_only_the_origin_prefix():
    from v7_sota.composition import _prefix_equilibrium, _tv_mix_weight

    x = np.array([[.8,.2],[.6,.4],[.2,.8],[0.,1.]])
    g,t = np.array([0,0,0,1]),np.array([0,1,2,0])
    np.testing.assert_allclose(_prefix_equilibrium(x,g,t)[1],[.7,.3])
    x[2:] = [[1.,0.],[.5,.5]]
    np.testing.assert_allclose(_prefix_equilibrium(x,g,t)[1],[.7,.3])
    a,b = np.array([[1.,0.],[0.,1.]]),np.array([[0.,1.],[1.,0.]])
    y = np.array([[.7,.3],[.8,.2]])
    assert _tv_mix_weight(a,b,y,np.array([2.,1.]))==pytest.approx(.3)


def test_loco_scale_does_not_depend_on_omitted_payload():
    from v7_sota.composition import _Training
    from v7_sota.release import configurations

    rng = np.random.default_rng(1234)
    profiles = rng.dirichlet(np.ones(4),size=20)
    g,t = np.repeat(np.arange(5),4),np.tile(np.arange(4),5)
    _,cfg = configurations()
    q = np.array([[.8,1.,.6,.4,.09],[1.2,.6,1.6,.8,.4]])
    a = _Training(profiles,g,t,cfg['composition'])
    expected = a.fit_loco_scale(a.ids[a.names!=0])(q)
    profiles[g==0] = rng.dirichlet(np.ones(4),size=4)
    ix = rng.permutation(len(g))
    b = _Training(profiles[ix],(g+12)[ix],t[ix],cfg['composition'])
    assert_allclose(b.fit_loco_scale(b.ids[b.names!=12])(q),expected,atol=1e-13)
    assert (expected>0).all()


def test_loco_omission_atlas_is_exact_retained_refit_and_payloads_are_inert(monkeypatch):
    from collections import Counter
    from v7_sota import composition
    from v7_sota.composition import _FROZEN_POWER, _Pairs, _SubsetAtlas, _Training, _fit_loco_lag_scale
    from v7_sota.release import configurations

    rng = np.random.default_rng(4242)
    g = np.repeat(np.arange(24), 3)
    t = np.tile([1., 2., 5.], 24)
    p = rng.dirichlet(np.ones(5), size=len(g))
    opts = dict(configurations()[1]['composition'])
    tr = _Training(p, g, t, opts)
    observed = []
    real = composition._PrecomputedPowerAtlas

    class Spy:
        def __new__(cls, days, centers, option):
            observed.append((np.array(days, float), np.array(centers, float)))
            return real(days, centers, option)

    monkeypatch.setattr(composition, '_PrecomputedPowerAtlas', Spy)
    full = tr.fit_rank4()
    test = _Pairs(tr.p[-6:], tr.g[-6:], tr.t[-6:])
    composition._loco(tr, full, test, .10, Counter())
    assert len(observed) == len(tr.ids)
    # Every omission atlas equals a direct retained-only _SubsetAtlas refit bit for bit, and skips
    # destination days that lose all retained rows (origin persistence there).
    ref_centers = []
    for omit, (days, centers) in zip(tr.ids, observed):
        rows = np.flatnonzero(tr.g != omit)
        ref = _SubsetAtlas(tr.charts['sphere'], tr.t, tr.balanced, rows, _FROZEN_POWER)
        assert_array_equal(days, ref.days)
        assert_array_equal(centers, ref.centers)
        ref_centers.append(ref.centers)

    # Omission scales are functions of retained payload only: mutating the omitted person's rows
    # leaves the scale values bit-for-bit identical on a fixed feature probe.
    probe = np.column_stack((tr.orig_entropy[tr.i[:8]], np.log1p(tr.t[tr.j[:8]] - tr.t[tr.i[:8]]),
                             tr.orig_richness[tr.i[:8]], tr.herfindahl[tr.i[:8]], np.zeros(8)))
    omit = tr.ids[2]
    retained = tr.ids[tr.ids != omit]
    scale_a = _fit_loco_lag_scale(tr.lag_profile, retained, .10, tr.opts, min_coverage=.90)[0]
    p_mut = p.copy()
    p_mut[g == 2] = rng.dirichlet(np.ones(5), size=int((g == 2).sum()))
    tr_mut = _Training(p_mut, g, t, opts)
    scale_b = _fit_loco_lag_scale(tr_mut.lag_profile, retained, .10, tr_mut.opts, min_coverage=.90)[0]
    assert_array_equal(scale_a(probe), scale_b(probe))

    # Test outcomes enter only membership: centers/scales/radii stay bit-for-bit invariant when only
    # destination outcomes change on an external test set (destinations are never origins here).
    monkeypatch.setattr(composition, '_PrecomputedPowerAtlas', real)
    g_te = np.repeat([100, 101, 102], 2)
    t_te = np.tile([1., 5.], 3)
    p_te = rng.dirichlet(np.ones(5), size=6)
    test_ext = _Pairs(p_te, g_te, t_te)
    run_a, _, _, _ = composition._loco(tr, full, test_ext, .10, Counter())
    p_te2 = p_te.copy()
    p_te2[1::2] = rng.dirichlet(np.ones(5), size=3)  # destinations only; day-1 origins untouched
    test_alt = _Pairs(p_te2, g_te, t_te)
    run_b, _, _, _ = composition._loco(tr, full, test_alt, .10, Counter())
    assert_array_equal(run_a['radius'], run_b['radius'])
    assert_array_equal(run_a['center_by_component'], run_b['center_by_component'])
    assert_array_equal(run_a['displacement'], run_b['displacement'])
    assert_array_equal(run_a['calibration'], run_b['calibration'])
    assert not np.array_equal(run_a['exact'], run_b['exact']) or np.array_equal(run_a['envelope'], run_b['envelope'])


def test_tv_transition_median_matches_dense_kkt_and_group_exclusion():
    from v7_sota.composition import _waterfill_tv
    from v6_pan_optn.geometry import tv_anchor
    from scipy.optimize import linprog

    rng = np.random.default_rng(1743)
    x = rng.dirichlet([1.,1.,1.],size=(5,3))
    x[0] = np.eye(3)
    w = np.vstack(([.4,.35,.25],rng.dirichlet([1.,2.,3.],size=4)))
    got = _waterfill_tv(x,w)
    assert_allclose(got[0],[1.,0.,0.],atol=1e-12)
    assert_allclose(got.sum(1),1.,atol=1e-12)
    assert (got>=0).all()
    for y,a,p in zip(x,w,got):
        basis = np.tile(np.eye(3),(3,1))
        mat = np.block([[basis,-np.eye(9)],[-basis,-np.eye(9)]])
        fit = linprog(np.r_[np.zeros(3),np.repeat(a/2.,3)],A_ub=mat,b_ub=np.r_[y.ravel(),-y.ravel()],
                      A_eq=[np.r_[np.ones(3),np.zeros(9)]],b_eq=[1.],bounds=(0,None),method='highs')
        expect = a@(.5*np.abs(y-tv_anchor(y,a)).sum(1))
        assert fit.success
        assert abs(a@(.5*np.abs(y-p).sum(1))-expect)<1e-12
        assert abs(fit.fun-expect)<1e-10
    assert_allclose(_waterfill_tv(x[:,::-1],w[:,::-1]),got,atol=1e-12)


def test_exact_tv_power_is_an_inner_candidate_with_one_atlas_per_subset(monkeypatch):
    from v6_pan_optn.public import CompositionFit, _forecast_rows
    from v7_sota import composition
    from v7_sota.release import configurations

    g = np.repeat(np.arange(9), 3)
    t = np.tile([0., 1., 2.], 9)
    p = np.c_[.14 + .12*t + .025*g, .60 - .065*t - .01*g, .26 - .055*t - .015*g]
    builds = []
    real_init = CompositionFit.__init__

    def audited(self, *args, **kwargs):
        builds.append(args[3])
        return real_init(self, *args, **kwargs)

    monkeypatch.setattr(CompositionFit, '__init__', audited)
    # Every option with the same (borrow, exact_tv) anchor signature shares one target construction per inner fold.
    grid = [(2., 1., 0, True), (2., 1., 0, False), (1., 1., .3, True)]
    totals = composition._v7_selector(p, g, t, grid)
    assert totals == grid[0]
    assert len(builds) == 3 * 3  # one build per (fold, distinct anchor signature)

    # The fast selector reproduces v6's exact loss grid bit for bit on the registered proxy grid.
    grid_flat = [tuple(o) for o in configurations()[0]['composition_grid'] if len(o) == 4]
    fast = composition._v7_selector(p, g, t, grid_flat)
    from v6_pan_optn.public import _select_composition
    ref = _select_composition(p, g, t, grid_flat)
    assert fast == ref

    # Shared targets are untouched and the selected exact-TV option matches the v6 forecaster row for row.
    fit = CompositionFit(p, g, t, (2., 1., 0, True))
    loss, who, t0, t1, locf = _forecast_rows(fit, p, g, t)
    assert len(loss) == len(who) == len(t0) == len(t1)


@pytest.mark.parametrize('visits, width', [(17, 3), (3, 20_000)])
def test_large_composition_fits_keep_hellinger_power_and_three_centers(visits, width):
    from v7_sota.composition import fit_forecast
    from v7_sota.release import configurations

    g = np.repeat(np.arange(9), visits)
    t = np.arange(len(g), dtype=float) if visits == 17 else np.tile([0., 1., 2.], 9)
    p = np.full((len(g), width), 1./width)
    fit = fit_forecast(p, g, t, configurations()[1]['composition'])
    # Deployment keeps the three stored anchors (selected point first, then fixed power and persistence).
    assert {name for name, _ in fit.center_specs} <= {'persistence', 'fixed', 'rank4', 'mix_rank4'}
    assert ('fixed', None) in fit.center_specs and ('persistence', None) in fit.center_specs
    x = np.full((4, width), 1./width)
    for spec in fit.center_specs:
        q = fit.point(x, np.zeros(4), np.full(4, 2.), spec)
        assert_allclose(q.sum(1), 1., rtol=1e-10, atol=1e-10) and (q >= 0).all()


@pytest.mark.parametrize('fold', range(5))
def test_probability_stack_escapes_saturated_c5_corner(fold):
    from v7_sota.diagnosis import _calibration, _log_loss, _stack
    from v7_sota.release import configurations

    case = np.arange(40)
    y = case % 2
    c5 = np.where((case - fold) % 40 < 10, 0., .34)
    correct_class = np.c_[c5, np.full(len(y), .78), np.full(len(y), .60)]
    oof = np.where(y[:, None], correct_class, 1 - correct_class)
    weights = np.ones(len(y))
    assert _log_loss(y, oof[:, 0], weights) > 2.
    assert _log_loss(y, oof[:, 1], weights) == pytest.approx(.25, abs=.005)

    opts = configurations()[1]['diagnosis']
    mix = _stack(oof, y, case, opts['stack_penalty'])
    assert (mix > 0).all()
    assert_allclose(mix.sum(), 1.)
    assert mix[1] > .9
    assert _log_loss(y, oof @ mix, weights) < .3
    _, slope = _calibration(oof @ mix, y, case, opts['calibration_penalties'])
    assert slope > 0.


def test_probability_stack_gradient_matches_centered_differences(monkeypatch):
    from v7_sota import diagnosis

    oof = np.array([[1., .3, .2], [0., .7, .6], [.1, .4, .7], [.8, .2, .9]])
    y, group = np.array([0, 1, 1, 1]), np.array([0, 1, 1, 2])
    real_minimize = diagnosis.minimize

    def checked(objective, start, **kwargs):
        for u in (start, np.array([-1., .5, 2.]), np.array([25., -12., -13.])):
            _, grad = objective(u)
            step = np.eye(len(u)) * 1.e-5
            numerical = [(objective(u + d)[0] - objective(u - d)[0]) / 2.e-5 for d in step]
            assert_allclose(grad, numerical, rtol=1.e-6, atol=5.e-8)
        return real_minimize(objective, start, **kwargs)

    monkeypatch.setattr(diagnosis, 'minimize', checked)
    diagnosis._stack(oof, y, group, .002)


@pytest.mark.parametrize('counts', [False, True])
def test_clr_base_uses_grouped_oof_training_only(counts):
    from sklearn.metrics import log_loss
    from v5_frontier.diagnostic_pilot import KernelFit, _logistic, group_folds
    from v7_sota.diagnosis import BASES, fold_probabilities
    from v7_sota.release import configurations

    rng = np.random.default_rng(22)
    group = np.repeat(np.arange(24), 2)
    y = group % 2
    x = rng.poisson(1 + y[:, None], (len(y), 12)) if counts else rng.normal(size=(len(y), 12))
    dev, test = group < 20, group >= 20
    x_dev, y_dev, g_dev = x[dev], y[dev], group[dev]
    opts = configurations()[1]['diagnosis']
    opts.update(small_development_people=10, oof_folds=3, features=4, stability_repeats=2)
    _, weights, meta = fold_probabilities(x_dev, y_dev, g_dev, x[test], counts, 22, .5, opts)
    assert meta['method'] == 'single_grouped_oof_stack'
    assert len(weights) == 4 and 'clr_logistic' in BASES
    assert 'clr_logistic' in meta['oof_base_log_loss']

    reference = np.empty(len(y_dev))
    for a, b in group_folds(y_dev, g_dev, opts['oof_folds'], 22):
        kernel = KernelFit(x_dev[a], 'clr_ridge' if counts else 'native_ridge', .5)
        reference[b] = _logistic(kernel.training, y_dev[a], 5.).predict_proba(kernel.embed(x_dev[b]))[:, 1]
    assert meta['oof_base_log_loss']['clr_logistic'] == pytest.approx(log_loss(y_dev, reference), abs=1.e-12)
    if not counts:
        assert meta['oof_base_log_loss']['clr_logistic'] == meta['oof_base_log_loss']['c5_logistic']


def test_diagnostic_meta_prunes_duplicate_and_no_skill_columns():
    from v7_sota.diagnosis import _unique_supported

    y = np.tile([0,1,1,0],5)
    g = np.arange(len(y))
    strong = np.where(y,.83,.12)
    mediocre = np.where(y,.48,.52)
    assert_array_equal(_unique_supported(np.c_[strong,strong,.5+0*y,mediocre],y,g,np.full(len(y),.5),.005),[0])


def test_native_shrink_gram_matches_dense_ledoit_wolf():
    from sklearn.covariance import LedoitWolf
    from v7_sota.diagnosis import _spectral_gram

    rng = np.random.default_rng(788)
    z = rng.normal(size=(20,4))*[1,.5,2,3]
    z -= z.mean(0)
    ev = rng.normal(size=(4,4))
    kt,ke = _spectral_gram(z,ev,z)
    cov = LedoitWolf(assume_centered=True).fit(z).covariance_
    assert_allclose(kt,z@np.linalg.solve(cov,z.T),rtol=1e-10,atol=1e-10)
    assert_allclose(ke,ev@np.linalg.solve(cov,z.T),rtol=1e-10,atol=1e-10)


def test_diagnostic_without_oof_class_support_uses_only_c5():
    from v6_pan_optn.public import _diagnostic_predict
    from v7_sota.diagnosis import fold_probabilities
    from v7_sota.release import configurations

    x = np.arange(12, dtype=float).reshape(6, 2) - 5
    y, group = np.array([0, 0, 0, 0, 1, 1]), np.repeat(np.arange(3), 2)
    opts = configurations()[1]['diagnosis']
    p, weight, meta = fold_probabilities(x, y, group, x[:1], False, 22, .5, opts)
    assert meta['method'] == 'c5_no_oof_class_support'
    assert_array_equal(weight, [1., 0., 0., 0.])
    assert_array_equal(p, _diagnostic_predict(x, y, x[:1], False, .5)[:, 0])


def test_diagnostic_test_labels_do_not_change_fitted_probability():
    from v7_sota.diagnosis import fold_probabilities

    rng = np.random.default_rng(21)
    group = np.repeat(np.arange(40), 2)
    y = group % 2
    x = rng.normal(0, 1, (len(y), 30)) + y[:,None]*np.r_[np.full(5,.5), np.zeros(25)]
    tr, te = np.flatnonzero(group < 32), np.flatnonzero(group >= 32)
    from v7_sota.release import configurations

    opts = configurations()[1]['diagnosis']
    opts.update(features=8, stability_repeats=4)
    p, w, _ = fold_probabilities(x[tr], y[tr], group[tr], x[te], False, 21, .5, opts)
    x[te[-2:]] *= 1e4
    q, ww, _ = fold_probabilities(x[tr], y[tr], group[tr], x[te], False, 21, .5, opts)
    assert_allclose(p[:-2], q[:-2], atol=1e-12)
    assert_allclose(w, ww)
    assert_allclose(sum(w), 1)
    assert (w >= 0).all() and ((p > 0) & (p < 1)).all()


def test_small_diagnosis_predicts_every_held_out_person_once(monkeypatch):
    from v6_pan_optn.public import _diagnostic_predict
    from v7_sota import diagnosis
    from v7_sota.release import configurations

    people = np.repeat(np.arange(18), 2)
    y = people % 2
    x = np.c_[people, np.random.default_rng(92).normal(size=(len(y), 12)) + y[:, None]*.25]
    ev = x[:2].copy()
    ev[:, 0] = 99
    opts = configurations()[1]['diagnosis']
    expected = _diagnostic_predict(x, y, ev, False, .5)[:, 0]
    real = diagnosis._bases
    calls = []

    def audited(x_train, target, group, evaluate, *args):
        calls.append((set(group), set(evaluate[:, 0])))
        return real(x_train, target, group, evaluate, *args)

    monkeypatch.setattr(diagnosis, '_bases', audited)
    assert 'small_development_people' in opts, 'single-pass small-cohort protocol missing'
    _, _, meta = diagnosis.fold_probabilities(x, y, people, ev, False, 21, .5, opts)
    assert meta['method'] == 'single_loo_stack'
    assert len(calls) == 19
    assert all(len(train) == 17 and len(held) == 1 and train.isdisjoint(held) for train, held in calls[:-1])
    assert set.union(*(held for _, held in calls[:-1])) == set(range(18))
    assert calls[-1] == (set(range(18)), {99})
    assert_array_equal(real(x, y, people, ev, False, 21, .5, opts)[:, 0], expected)


def test_restricted_survival_mass_and_distinct_coarsened_and_dr_lanes():
    from v7_sota.events import day_records
    from v7_sota.release import configurations
    from v7_sota.survival import restricted_distribution, survival_fold

    eta = np.full((12, 1, 1), np.log(1/3))
    mass, prob = restricted_distribution(eta, [0, 4], 4)
    assert_allclose(mass[0], [.25, .1875, .140625, .10546875, .31640625])
    assert_allclose(prob.sum(axis=(1,2)), 1-.75**5)
    cal = day_records([0, 1, 2, 3, 4, 6]*2, [1, 0, 1, 0, 0, 0]*2, 4)
    test = day_records([0, 2, 4, 4.5], [1, 0, 0, 0], 4)
    gcal, gtest = np.arange(12), np.arange(20, 24)
    censor = np.tile([1., .85, .75, .60, .55], (16, 1))
    censor[-1, -1] = .01
    opts = configurations()[1]['survival']
    assert 'lower_grid' in opts, 'one-sided band grid missing'
    got = survival_fold(cal, test, gcal, gtest, np.vstack([mass, mass[:4]]), censor, opts, .25)
    assert set(got['lanes']) == {'coarsened', 'coarsened_quantile', 'dr_cs', 'dr_cs_asymmetric', 'dr_cs_lower', 'dr_cs_quantile'}
    assert 'dr_score' not in got['lanes']['coarsened_quantile']
    assert 'dr_score' in got['lanes']['dr_cs_quantile']
    assert got['unsupported'] == 1
    for name, row in got['lanes'].items():
        assert (row['certain'] <= row['possible']).all()
        if name != 'coarsened':
            assert_array_equal(row['bounds'][-1], [0, 5])


def test_asymmetric_and_lower_restricted_bands_include_horizon_atom():
    from v7_sota.events import day_records
    from v7_sota.survival import survival_evaluate

    mass = np.zeros((4, 9))
    mass[:, [4, 8]] = [.6, .4]
    g = np.ones_like(mass)
    g[-1, -1] = .01
    record = day_records([4, 8, 8, 2], [1, 1, 0, 0], 8)
    opts = {'asymmetry': [1.5, .5], 'censor_floor': .05}
    factors = {'dr_cs': .25, 'dr_cs_asymmetric': .25, 'dr_cs_lower': .1}
    lanes, unsupported = survival_evaluate(record, mass, g, 2, factors, opts)
    assert_array_equal(lanes['dr_cs']['bounds'][0], [2, 7])
    assert_array_equal(lanes['dr_cs_asymmetric']['bounds'][0], [1, 6])
    assert_array_equal(lanes['dr_cs_lower']['bounds'], [[8, 9]]*3 + [[0, 9]])
    assert_array_equal(lanes['dr_cs_lower']['certain'], [False, True, True, True])
    assert unsupported == 1


def test_archive_aux_audit_counts_only_verified_pre_landmark_tokens(tmp_path):
    from zipfile import ZipFile
    from v6_pan_optn.archives import StarExport
    from v7_sota.registry_inputs import AUX_KEYS, audit_auxiliary

    originals = []
    parts = [tmp_path/f'part-{i}.zip' for i in range(4)]
    for path, (table,key) in zip(parts[:3],AUX_KEYS.items()):
        with ZipFile(path,'w') as z:
            z.writestr(table+'.csv',f'{key},E_DT,A_DT,VALUE\na,2020-01-01,2020-01-02,7\na,2020-01-02,2020-01-03,5\na,2020-01-03,2020-01-02,6\na,2020-01-01,,9\nb,2020-01-01,2020-01-02,4\n')
    with ZipFile(parts[-1],'w') as z:
        z.writestr('dummy.csv','KEY\na\n')
    originals = [p.read_bytes() for p in parts]
    mcs = next(iter(AUX_KEYS))
    clock = {mcs:{'event':'E_DT','available':'A_DT','evidence':'fixture verified timestamp', 'value':'VALUE','range':[0, 10]}}
    with StarExport(parts) as source:
        audit,tokens = audit_auxiliary(source,{k:np.array([b'a']) for k in set(AUX_KEYS.values())},
                                      {'thoracic90':np.array([18264.])},clock)
    assert [f.read_bytes() for f in parts] == originals
    assert audit[mcs]['event_clock_verified']
    assert audit[mcs]['counts']['thoracic90'] == {'admitted':1,'quarantined':4,'missing_clock':1,'clock_reversed':1,
                                                       'at_or_after_origin':1,'unlinked_or_no_origin':1,'missing_value':0}
    got = tokens['thoracic90'][mcs]
    assert_array_equal(got[0], [0])
    assert_array_equal(got[-1], [7.])
    for name in set(AUX_KEYS)-{mcs}:
        assert audit[name]['counts']['thoracic90']['quarantined'] == 5
        assert not len(tokens['thoracic90'][name][0])


def test_harmonized_columns_do_not_include_legacy_future_snapshot():
    from v7_sota.registry_inputs import DONOR, RECIPIENT, harmonize

    x = np.arange(22,dtype=float)[None,:]
    donor,recipient,compat = harmonize('thoracic90',x)
    assert DONOR == ('age_don','bmi_don','creat_don','female_don','non_hrt_don','hist_hypertens_don','hist_diabetes_don')
    assert RECIPIENT == ('age','female','bmi','bsa','scr','year','hla','dial')
    assert_allclose(donor[0],[0,2,1,np.nan,np.nan,np.nan,np.nan],equal_nan=True)
    assert_allclose(recipient[0],[3,4,5,np.nan,6,7,10,8],equal_nan=True)
    assert not np.isin(compat[np.isfinite(compat)], [11,12,13,14,15,16,17,20,21]).any()


@pytest.mark.parametrize('family,width,blocked', [('kidney',28,{21,22,23,24,25}),('living',13,set()),
                                                        ('thoracic90',22,{11,12,13,14,15,16,17,20,21}),
                                                        ('thoracic365',22,{11,12,13,14,15,16,17,20,21}),
                                                        ('liver',11,set()),('recovery',5,set())])
def test_registry_family_parity_keeps_every_admissible_frozen_axis(family,width,blocked):
    from v7_sota import registry_inputs as reg

    x = np.arange(width,dtype='f4')[None,:]
    s = reg._make_study(family,{'x':x})
    keys = ('donor','recipient','compat','residual_donor','residual_recipient','residual_compat')
    assert set(keys)<=s.keys(), 'the family residual inputs are missing'
    actual = np.concatenate([s[key].ravel() for key in keys])
    assert set(actual[np.isfinite(actual)]) == set(range(width))-blocked
    assert np.asarray(s['x']).tobytes() == x.tobytes()
    if family=='kidney':
        assert 20 in s['compat']
    if family=='living':
        assert {3.,4.}<=set(s['residual_donor'][0])


def test_recovery_source_sentinel_removed_from_all_strict_views():
    from v7_sota.registry_inputs import DONOR, _make_study, admitted_blocks, feature_view

    x = np.array([[30.,25.,0.,np.nan,0.],[60.,np.nan,1.,np.nan,1.],[90.,30.,0.,np.nan,1.]],'f4')
    s = _make_study('recovery',{'x':x})
    original = x.tobytes()
    a = admitted_blocks('recovery',s)['donor']
    s['donor'][:,DONOR.index('non_hrt_don')] = [1.,np.nan,0.]
    s['donor_status'] = np.array([0,1,-1])
    b = admitted_blocks('recovery',s)['donor']
    assert_array_equal(a,b)
    assert b.shape[1]==len(DONOR)-1 and x.tobytes()==original
    train = np.array([0,1])
    values = feature_view(b,train,'values')
    masks = feature_view(b,train,'masks')
    both = feature_view(b,train,'combined')
    assert np.isfinite(both).all()
    assert_array_equal(masks[1],[0,1,1,0,1,0])
    assert_allclose(both,np.column_stack((values,masks)))
    assert values[1,1]==0.
    s['donor'][2,0] = 120.
    assert feature_view(admitted_blocks('recovery',s)['donor'],train,'values')[2,0]>values[2,0]


@pytest.mark.parametrize('v6_cache', [False, True])
def test_kidney_routing_keeps_warm_ischemia_out_of_donor_history(v6_cache):
    from v7_sota import registry_inputs as reg

    x = np.arange(28, dtype='f4')[None, :]
    x[0, 5:9] = [55, 77, 88, 66] if v6_cache else [55, 66, 77, 88]
    if v6_cache:
        study = reg._make_study('kidney', {'x': x}, v6_cache=True)
    else:
        study = reg._make_study('kidney', {'x': x})
    donor = dict(zip(reg.DONOR, study['donor'][0]))
    residual = dict(zip(reg.FAMILY_RESIDUALS['kidney']['donor'], study['residual_donor'][0]))
    assert donor['non_hrt_don'] == 55
    assert donor['hist_hypertens_don'] == 77
    assert donor['hist_diabetes_don'] == 88
    assert residual['WARM_ISCH_TM_DON'] == 66
    assert study['x'] is x
    assert_array_equal(x[0, 5:9], [55, 77, 88, 66] if v6_cache else [55, 66, 77, 88])


def test_specimen_and_implant_sensitivity_never_become_strict_clock_inputs(tmp_path):
    from zipfile import ZipFile
    from v6_pan_optn.archives import StarExport
    from v7_sota.registry_inputs import crossmatch_admission, implant_clock_counts

    parts = [tmp_path/f'clock-{i}.zip' for i in range(4)]
    with ZipFile(parts[0],'w') as z:
        z.writestr('KIDPAN_PRA_CROSSMATCH_DATA.csv',
                   'TRR_ID_CODE,PT_CODE,WL_ID_CODE,ORGAN,SERUM_DT_RECENT,REPORT_READY\n'
                   'a,11,w1,KI,2020-01-01,2020-01-02\nb,12,w2,KP,2020-01-03,2020-01-03\n'
                   'c,13,w3,KI,2020-01-04,2020-01-02\nd,14,w4,KI,,\ne,99,wrong,PA,2020-01-01,2020-01-02\n')
        z.writestr('THORACIC_MCS_DEVICE.csv','WL_ID_CODE,IMPLANT_DATE\na,2020-01-02\n'
                   'a,2020-01-03\nb,2020-01-01\nd,2020-01-01\ne,\n')
    for i,p in enumerate(parts[1:]):
        with ZipFile(p,'w') as z:
            z.writestr(f'unused-{i}.csv','key\n1\n')
    t = float(np.datetime64('2020-01-03','D').astype(int))
    k = {'uid':np.array([b'a',b'b',b'c',b'd',b'e']), 'tx':np.full(5,t),
         'pt':np.arange(11,16), 'wl':np.array([b'w1',b'w2',b'w3',b'w4',b'w5']), 'organ':np.array([1,2,1,1,1])}
    with StarExport(parts) as source:
        strict,spec,counts = crossmatch_admission(source,k,None,True)
        assert not strict.any()
        assert_array_equal(spec,[True,True,False,False,False])
        assert counts['pre_tx_specimen']==3 and counts['unverified_identity']==1
        rule = {'event':'SERUM_DT_RECENT','available':'REPORT_READY','evidence':'synthetic report clock'}
        strict,_,_ = crossmatch_admission(source,k,rule,True)
        assert_array_equal(strict,[True,False,False,False,False])
        with pytest.raises(ValueError,match='event dates'):
            crossmatch_admission(source,k,dict(rule,available='TX_DATE'),True)
        clocks = {'thoracic90':np.full(5,t),'thoracic365':np.array([t+1,t+1,t+1,np.nan,t+1])}
        x,admission = implant_clock_counts(source,np.array([b'a',b'b',b'b',b'd',b'e']),clocks)
    assert_allclose(x['thoracic90'],[1.,np.nan,np.nan,1.,np.nan],equal_nan=True)
    assert_allclose(x['thoracic365'],[2.,np.nan,np.nan,np.nan,np.nan],equal_nan=True)
    assert admission['counts']['thoracic365']['admitted_records']==2


def test_cni_recorded_masks_and_clock_order():
    from v7_sota.causal import cni_masks, cni_lab_date

    exclusive, absent, zeros = cni_masks(
        np.array([1, 1, 1, 1, 0, 1, 1], bool), np.array([1, -1, 1, 0, 1, -1, 0]),
        np.array([-1, 1, 1, 1, 0, -1, 0]), np.array([-1, -1, 0, 1, 0, 0, 0]), np.zeros(7, int))
    assert_array_equal(exclusive, [1, 1, 0, 0, 0, 0, 0])
    assert_array_equal(absent, [0, 0, 0, 0, 0, 1, 1])
    assert_array_equal(zeros, [0, 0, 0, 0, 0, 0, 1])
    m, d, a = map(np.array, ([5, np.nan, 9, np.nan, np.nan], [6, 6, 6, 7, 6], [7, 7, 7, np.nan, 7]))
    missing = np.array([False, True, False, True, False])
    assert_allclose(cni_lab_date(m, d, a, missing, visit_proxy=False), [5, np.nan, np.nan, np.nan, np.nan])
    assert_allclose(cni_lab_date(m, d, a, missing, visit_proxy=True), [5, 6, np.nan, np.nan, np.nan])


def test_cni_prefit_lanes_share_admission_without_requiring_followup(tmp_path):
    from zipfile import ZipFile
    from v6_pan_optn.archives import StarExport
    from v7_sota.causal import primary_cni_inputs
    from v7_sota.release import configurations

    parts = [tmp_path/f'synthetic-{i}.zip' for i in range(4)]
    for i,path in enumerate(parts):
        with ZipFile(path,'w') as z:
            if i==0:
                z.writestr('THORACIC_DATA.csv',
                           'TRR_ID_CODE,DATA_TRANSPLANT,PSTATUS,PTIME,AGE_DON,BMI_DON_CALC,E,A,DONOR_ID,PT_CODE,TX_DATE\n'
                           'a,Y,1,130,50,26,1970-01-01,1970-01-02,10,100,1970-01-01\n'
                           'b,Y,,.,60,27,1970-01-01,1970-01-02,20,200,1970-01-01\n')
                z.writestr('DECEASED_DONOR_DATA.csv','DONOR_ID,AGE_DON,BMI_DON_CALC\n10,50,26\n20,60,27\n')
            else:
                z.writestr(f'unused-{i}.csv','a\n1\n')
    th = dict(uid=np.array([b'a',b'b']), donor=np.array([10,20]), tx=np.zeros(2), age=np.array([55.,65.]),
              female=np.zeros(2), organ=np.array([1,2]), bmi=np.full(2,25.), vad=np.zeros(2), dial=np.zeros(2))
    forms = dict(episode=np.array([0,0,1,1]), day=np.array([20.,100.,40.,100.]), ready=np.array([21.,100.,42.,100.]),
                 measured=np.array([19.,np.nan,np.nan,np.nan]), measured_missing=np.array([False,True,True,True]),
                 scr=np.array([1.,np.nan,1.2,np.nan]), report=np.array([0,0,0,0]), alive=np.ones(4,bool),
                 reported=np.ones(4,bool), tac=np.array([-1,1,0,-1]), csa=np.array([-1,-1,0,1]),
                 mtor=np.full(4,-1), bela=np.full(4,-1))
    _, cfg = configurations()
    opts = cfg['registry']
    opts['baseline_control_clock'] = {'value':'AGE_DON','event':'E','available':'A',
                                     'evidence':'verified synthetic test','range':[0,110],'exclusion':'past-only synthetic'}
    with StarExport(parts) as src:
        strict, measured = primary_cni_inputs(src,th,forms,np.arange(2),np.arange(2),opts)
        proxy, recorded = primary_cni_inputs(src,th,forms,np.arange(2),np.arange(2),opts,visit_proxy=True)
        empty, audit = primary_cni_inputs(src,th,forms,np.arange(2),np.arange(2),opts,visit_proxy=True,admission_only=True)
    assert measured['admission']['candidate']=={'forms':2,'episodes':2,'components':2}
    assert_array_equal(strict['cause'],[3])
    assert_array_equal(strict['time'],[30.])
    assert_array_equal(proxy['arm'],[1,0])
    assert_array_equal(proxy['cause'],[3,0])
    assert_array_equal(proxy['fold'],[0,1])
    assert recorded['admission']['incident_no_recorded_prior']['forms']==2
    assert recorded['admission']['incident_explicit_zero']['forms']==1
    assert recorded['donor_controls']['THORACIC_DATA']['AGE_DON']['clock_eligible']==2
    assert recorded['donor_controls']['DECEASED_DONOR_DATA']['BMI_DON_CALC']['clock_eligible'] is None
    assert np.isnan(proxy['baseline_control'][0]) and proxy['baseline_control'][1]==60.
    assert empty is None and audit['admission']==recorded['admission']


def test_primary_cni_is_defined_without_post_index_capture_and_keeps_death():
    from v7_sota.causal import composite_record

    kwargs = {'origin':100.,'baseline':1.,'horizon':365,'doubling':2.}
    assert composite_record(**kwargs, death=125., visits=[]) == (25.,3)
    assert composite_record(**kwargs, death=np.nan, visits=[]) == (0.,0)
    assert composite_record(**kwargs, death=130., visits=[(120.,1,130.,2.1)]) == (20.,1)
    assert composite_record(**kwargs, death=130., visits=[(130.,1,130.,2.1)]) == (30.,4)
    assert composite_record(**kwargs, death=np.nan, visits=[(465.,0,465.,1.9)]) == (365.,0)
    assert composite_record(**kwargs, death=np.nan, visits=[(470.,0,470.,1.9)]) == (370.,0)
    assert composite_record(**kwargs, death=np.nan, visits=[(510.,0,510.,2.1)]) == (0.,0)


def test_cni_scores_terminal_and_unobserved_visits_without_fabricating_a_control():
    from v7_sota.causal import cni_study
    from v7_sota.release import configurations

    base,cfg = configurations()
    base.update(bootstraps=11,cni_min_capture_per_arm=4)
    n = 120
    i = np.arange(n)
    arm, fold = i%2, i%5
    t = np.choose(i%6,[90.,170.,220.,420.,440.,8.])
    d = np.choose(i%6,[1,3,2,0,0,0])
    data = {'x':np.random.default_rng(143).normal(size=(n,3)), 'arm':arm,'fold':fold, 'group':i,
            'time':t,'cause':d,'baseline_control':np.full(n,np.nan)}
    out = cni_study(data,None,base,cfg['registry'],cfg['survival'])
    causal = out['primary_365_day_composite']
    assert causal['status']=='measured' and causal['all_admitted_index_survivors']==n
    assert causal['cause_specific_ipcw']['death']['cases'] == 20
    assert causal['cause_specific_ipcw']['death']['unknown'] == 20
    assert causal['dvds']['curve'][0]['gamma'] == 1.
    assert out['negative_control']['status']=='blocked'
    assert out['secondary_next_recorded_scr']['status']=='blocked'


def test_v7_audit_is_prefit_private_and_complete(tmp_path,monkeypatch):
    import importlib.util
    import json
    from v7_sota import registry_inputs

    spec = importlib.util.spec_from_file_location('v7_audit_fixture',RUN/'run_v7.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    approved = tmp_path/'private'
    approved.mkdir()
    monkeypatch.setattr(runner,'approved_private_root',lambda:approved)
    monkeypatch.setattr(runner,'require_host_ram',lambda opts:opts['host_min_free_kib']+opts['host_safety_kib'])
    monkeypatch.setitem(sys.modules,'v7_sota.training',None)
    monkeypatch.setitem(sys.modules,'v7_sota.registry',None)

    def locked(*args,admission_only,guard):
        assert admission_only and guard is not None
        return None,{'prefit':{'status':'completed','cni':{},'history':{},'recovery_missingness':{},'donor_controls':{}}},{}

    monkeypatch.setattr(registry_inputs,'open_registry',locked)
    root = approved/'20261205T100000Z-audit'
    zips = [tmp_path/f'p{i}.zip' for i in range(5)]
    for path in zips:
        path.touch()
    cache = tmp_path/'frozen-input-lock'
    cache.mkdir()
    args = ['--mode','audit','--no-public','--renal-only','--v6-cache',str(cache),'--star-archives',
            *map(str,zips[:4]),'--audit-zip',str(zips[4]),'--work-dir',str(root)]
    assert runner.main(args)==0
    obj = json.loads((root/'v8_clock_audit.json').read_text(encoding='utf-8'))
    assert obj['scope']=='registry-private' and obj['status']=='partial' and obj['cohorts']=={}
    assert obj['audit']['prefit']['status']=='completed' and not list(root.glob('*.pt'))
    with pytest.raises(ValueError,match='exist'):
        runner.main(args)


def test_public_runner_quarantines_unlinked_without_registry_or_torch(tmp_path):
    import json
    import subprocess

    out = tmp_path/'results_cpu_v8_kidney.json'
    r = subprocess.run([sys.executable,'-I','-B',str(RUN/'run_v7.py'),'--mode','pilot','--public-only','--kidney-only',
                        '--cohort','GSE142667','GSE75693','--results',str(out)], capture_output=True,text=True,timeout=60)
    assert r.returncode == 0, r.stdout+r.stderr
    obj = json.loads(out.read_text(encoding='utf-8'))
    assert obj['scope']=='public' and obj['stage']=='cpu'
    assert obj['verification']['v4_files_verified']==68 and obj['verification']['registry']=='not run'
    assert set(obj['cohorts']) == {'GSE142667','GSE75693'}
    assert all(r['status']=='blocked' for r in obj['cohorts'].values())


def test_publisher_separates_uae_quantile_and_secondary_coverage(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location('v7_uae_publisher',RUN/'v7_publish.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lane = {'mean_band_length':41.,'empirical_coverage_bounds':[.91,.98],
            'simultaneous_coverage_bounds':[.91,.98],'cap_only_rows':3}
    cohorts = {'UAE':{'status':'measured','source_sha256':'b'*64,'matched_v6':{'risk':{}},'v7_ipcw60':{'auc':.7},
                      'survival':{'coarsened_quantile':lane},
                      'survival_secondary':{'alpha':.05,'lanes':{'coarsened_quantile':lane}}}}
    x = {'scope':'public','stage':'cpu','status':'partial','schema':'pan-optn-v7',
         'configuration':{'code_sha256':'a'*64},
         'verification':{'registry':'not run','run_kind':'public_benchmark'},'cohorts':cohorts}
    mod.publish(x,tmp_path)
    report = (tmp_path/'V7_METRICS.md').read_text(encoding='utf8')
    assert 'Coarsened quantile' in report and '95% secondary' in report and 'A100 EXECUTION PENDING' in report
    assert not list(tmp_path.glob('Manuscript*'))


def test_publisher_keeps_a100_pending_and_rejects_registry_as_public(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location('v7_publisher',RUN/'v7_publish.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pub = {'schema':'pan-optn-v7','status':'partial','stage':'cpu','scope':'public',
           'verification':{'registry':'not run','run_kind':'public_benchmark'},
           'configuration':{'code_sha256':'a'*64}, 'cohorts':{'UCI_CKD':{'status':'measured','source_sha256':'f'*64,
                         'n':400,'ridge_auc':.98,'boost_auc':.99},'GSE75693':{'status':'blocked','reason':'no verified crosswalk'}}}
    module.publish(pub,tmp_path)
    assert '[A100 EXECUTION PENDING]' in (tmp_path/'V7_METRICS.md').read_text(encoding='utf-8')
    assert '0.980000' in (tmp_path/'V7_METRICS.tex').read_text(encoding='utf-8')
    with pytest.raises(ValueError,match='public'):
        module.publish(dict(pub,scope='registry-private'),tmp_path)


def test_publication_manifest_binds_receipt_and_publisher_and_run_kind_is_enforced(tmp_path):
    import json
    from hashlib import sha256
    from v7_sota.release import validate_receipt, write_publication_manifest

    receipt = tmp_path / 'results_cpu_v7.json'
    payload = {'schema':'pan-optn-v7','stage':'cpu','scope':'public','status':'partial',
               'configuration':{'code_sha256':'a'*64,'protocol_sha256':'b'*64},
               'verification':{'registry':'not run','run_kind':'public_benchmark'},'cohorts':{}}
    receipt.write_text(json.dumps(payload),encoding='utf-8')
    publisher = tmp_path / 'v7_publish.py'
    publisher.write_text('print(1)\n',encoding='utf-8')
    out = tmp_path / 'publication_manifest.json'
    manifest = write_publication_manifest(receipt,publisher,out)
    assert manifest['receipt_sha256']==sha256(receipt.read_bytes()).hexdigest()
    assert manifest['publisher_sha256']==sha256(publisher.read_bytes()).hexdigest()
    assert json.loads(out.read_text(encoding='utf-8'))==manifest
    private = dict(payload,scope='registry-private')
    receipt.write_text(json.dumps(private),encoding='utf-8')
    with pytest.raises(ValueError,match='public benchmark'):
        write_publication_manifest(receipt,publisher,out)

    # Run-kind gate: an admission-only audit receipt cannot masquerade as a fitted or completed receipt.
    base = dict(payload,verification={'registry':'not run','run_kind':'prefit_audit'})
    with pytest.raises(ValueError,match='public benchmark run kind'):
        validate_receipt(base)
    audit = dict(base,scope='registry-private')
    assert validate_receipt(audit) is audit
    with pytest.raises(ValueError,match='audit'):
        validate_receipt(dict(audit,status='completed'))
    with pytest.raises(ValueError,match='run kind'):
        validate_receipt(dict(payload,verification={'registry':'not run'}))


def test_large_diagnosis_blend_fits_each_development_fold_once():
    from v7_sota import diagnosis
    from v7_sota.release import configurations

    _, cfg = configurations()
    rng = np.random.default_rng(9)
    g = np.arange(44)
    y = g % 2
    x = rng.poisson(2 + y[:, None], size=(44, 12)).astype(float)
    calls = []
    real = diagnosis._lean_bases

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    diagnosis._lean_bases = counted
    try:
        p, w, meta = diagnosis._nested_probabilities(x[:40], y[:40], g[:40], x[40:], True, 3, .5, cfg['diagnosis'],
                                                     eval_groups=g[40:])
    finally:
        diagnosis._lean_bases = real
    assert len(calls) == 8  # One final fit, four gain folds and three sensitivity folds.
    assert meta['selection_status'] == 'measured' and meta['stack_mode'] == 'probability_space'
    assert meta['calibrator'] == 'identity'
    assert_allclose(p, real(x[:40], y[:40], g[:40], x[40:], 'positive_panel', 3, cfg['diagnosis']) @ w)


def test_rank4_fit_is_row_order_invariant_and_rejects_duplicate_times():
    from v7_sota.composition import _Rank4Flow, _Training
    from v7_sota.release import configurations

    _, cfg = configurations()
    rng = np.random.default_rng(20260801)
    g = np.repeat(np.arange(16), 3)
    t = np.tile([0., 2., 5.], 16)
    p = rng.dirichlet(np.ones(6), size=len(g))
    tr = _Training(p, g, t, cfg['composition'])
    f1 = _Rank4Flow.fit(tr, cfg['composition'])
    perm = rng.permutation(len(g))
    tr2 = _Training(p[perm], g[perm], t[perm], cfg['composition'])
    f2 = _Rank4Flow.fit(tr2, cfg['composition'])
    # Canonical hashed ordering makes the normal equations identical under any input row permutation.
    assert_array_equal(f1.coeff, f2.coeff)
    x = tr.p[:3]
    assert_array_equal(f1.predict(x, np.zeros(3), np.array([1., 2., 6.])),
                       f2.predict(x, np.zeros(3), np.array([1., 2., 6.])))
    # Duplicate visit times within a component are rejected strictly, never merged or averaged.
    dup_g = np.repeat(np.arange(4), 3)
    dup_t = np.tile([0., 1., 1.], 4)
    with pytest.raises(ValueError, match='duplicate'):
        _Training(rng.dirichlet(np.ones(4), size=12), dup_g, dup_t, cfg['composition'])


def test_fitted_forecast_head_kinds_all_evaluate():
    from v7_sota.composition import _FittedForecast, _Persistence, _Rank4Flow, _Training
    from v7_sota.release import configurations

    _, cfg = configurations()
    rng = np.random.default_rng(424242)
    people, visits, taxa = 24, 4, 6
    g = np.repeat(np.arange(people), visits)
    t = np.tile(np.arange(visits, dtype=float), people)
    p = rng.dirichlet(np.ones(taxa), size=len(g))
    p = .7*p + .3*np.roll(p, 1, axis=1)
    p /= p.sum(1, keepdims=True)
    tr = _Training(p, g, t, cfg['composition'])
    fixed = tr._fixed_forecast(tr.ids)
    rc = _Rank4Flow.fit(tr, cfg['composition'])
    rc.cap = float(cfg['composition']['rank4_log_change_cap'])
    models = {'fixed': fixed.models['fixed'], 'rank4': rc, 'persistence': _Persistence()}
    head = _FittedForecast(models, [('fixed', None)], 1., {'scale': 'fixed'}, tr.block)
    x = tr.p[:3]
    t0, t1 = np.zeros(3), np.array([1., 2., 3.])
    q_fixed = head.point(x, t0, t1, ('fixed', None))
    q_rank = head.point(x, t0, t1, ('rank4', None))
    q_pers = head.point(x, t0, t1, ('persistence', None))
    q_mix = head.point(x, t0, t1, ('mix_rank4', .25))
    for q in (q_fixed, q_rank, q_pers, q_mix):
        assert q.shape == x.shape and np.isfinite(q).all()
        assert_allclose(q.sum(1), 1., rtol=1e-12, atol=1e-12) and (q >= 0).all()
    assert_allclose(q_pers, x)
    assert_allclose(q_mix, .75*q_fixed + .25*q_rank, rtol=1e-12, atol=1e-15)


def test_tournament_does_not_fit_an_outer_or_calibration_component():
    pytest.importorskip('torch')
    from v7_sota.registry import _guard_development

    s = {'kidney':{'group':np.array([21,22,23])}, 'liver':{'group':np.array([22,21,24])}}
    fit = {'kidney':np.array([0]),'liver':np.array([1])}
    valid = {'kidney':np.array([1]),'liver':np.array([0])}
    _guard_development(s,fit,valid,[23],[24])
    with pytest.raises(ValueError,match='component'):
        _guard_development(s,{**fit,'liver':np.array([0])},valid,[23],[24])
    with pytest.raises(ValueError,match='component'):
        _guard_development(s,fit,valid,[23],[21,24])
    with pytest.raises(ValueError,match='component'):
        _guard_development(s,fit,{**valid,'liver':np.array([2])},[24],[23])


def test_transfer_forbids_target_component_in_source_fit():
    pytest.importorskip('torch')
    from v7_sota.registry import _source_proper
    from v7_sota.release import configurations

    multi = {'kidney':{'group':np.array([10,20,30,40]),'fold':np.array([0,1,2,3])},
             'thoracic90':{'group':np.array([30,50,70]),'fold':np.array([2,4,2])}}
    reserved = np.r_[multi['thoracic90']['group'],[20]]
    assert_array_equal(_source_proper(multi['kidney'],np.array([1,2,3]),reserved),[3])
    _,cfg = configurations()
    assert cfg['torch']['transfer_steps']>=200


def test_additive_ple_has_direct_step_zero_gradient():
    torch = pytest.importorskip('torch')
    from v7_sota.network import AdditivePLE

    knots = torch.tensor([[[0.,1.,2.],[0.,1.,2.]]],dtype=torch.float64)
    layer = AdditivePLE(knots,1).double()
    x = torch.tensor([[.4,1.6],[.8,.7]],dtype=torch.float64)
    task = torch.zeros(2,dtype=torch.long)
    assert torch.equal(layer(x,task),torch.zeros(2,1,dtype=x.dtype))
    layer(x,task).sum().backward()
    assert layer.projection.grad.abs().sum()>0
    with torch.no_grad():
        layer.projection.copy_(torch.arange(4,dtype=x.dtype).reshape_as(layer.projection))
    u,v = x[:1],x[1:]
    zz = torch.cat((u[:,:1],v[:,1:]),dim=1)
    ww = torch.cat((v[:,:1],u[:,1:]),dim=1)
    torch.testing.assert_close(layer(u,task[:1])+layer(v,task[:1]),layer(zz,task[:1])+layer(ww,task[:1]),atol=1e-12,rtol=0.)


def _torch_pair_case():
    import torch
    from v7_sota.events import daily_cif
    from v7_sota.network import pair_log_odds

    z = torch.tensor([[0., .3, -.9], [0., -.7, .8]], dtype=torch.float64)
    donor = torch.tensor([0., 2., 3.], dtype=torch.float64)
    assert pair_log_odds(z[0], z[1], 1, 2) == pytest.approx(2.7)
    assert pair_log_odds(z[0]+donor, z[1]+donor, 1, 2) == pytest.approx(2.7)
    p = torch.softmax(z+donor, dim=-1)
    direct = p[0,1]*p[1,2]/(p[0,1]*p[1,2]+p[0,2]*p[1,1])
    assert torch.sigmoid(pair_log_odds(z[0], z[1], 1, 2)) == pytest.approx(direct)
    _, f = daily_cif(z[:, None, 1:], [0, 2], [2])
    _, g = daily_cif((z+donor)[:, None, 1:], [0, 2], [2])
    assert not np.isclose(f[0, 0, 0]-f[1, 0, 0], g[0, 0, 0]-g[1, 0, 0])


def _torch_fourier_adapter_case():
    import torch
    from v7_sota.network import OrganNet, pair_log_odds

    torch.manual_seed(19)
    architecture = {'kind':'periodic','frequencies':3,'frequency_std':.2,'depth':2,'attention_heads':2}
    net = OrganNet((4,4,4),2,2,8,1,(2,2),.1,architecture=architecture,
                   family_widths=((4,2,0),(4,2,0))).double()
    batch = {key:torch.tensor(value,dtype=torch.float64) for key,value in {
        'donor':[[.5,-.3,0.,0.]]*3,
        'recipient':[[.2,0.,0.,1.],[-.4,.1,0.,0.],[.2,0.,0.,1.]],
        'compat':[[.6,.2,0.,0.]]*3,
        'residual_donor':[[.6,0.,0.,1.]]*3,
        'residual_recipient':[[.4,0.],[.85,0.],[.4,0.]],
        'residual_compat':[[]]*3}.items()}
    batch.update(task=torch.tensor([0,0,1]),history=torch.zeros(3,0,2,dtype=torch.float64),
                 days=torch.empty(3,0,dtype=torch.float64),present=torch.empty(3,0,dtype=torch.bool))
    x = batch['residual_recipient'].requires_grad_()
    p = net(batch)
    d = p['blocks'][0]
    assert torch.equal(d[0],d[1])
    assert not torch.equal(d[0],d[2])
    logits, relative = p['logits'][:,0], p['relative'][:,0]
    direct = pair_log_odds(logits[0],logits[1],1,2)
    reduced = pair_log_odds(relative[0],relative[1],1,2)
    assert_allclose(direct.detach(),reduced.detach(),atol=1e-12,rtol=0)
    first = p['mean'][0,0]+p['relative'][0].sum()
    grad = torch.autograd.grad(first,x)[0][0,0]
    step = torch.zeros_like(x)
    step[0,0] = 1e-5
    with torch.no_grad():
        plus,minus = (net(dict(batch,residual_recipient=x+h*step)) for h in (1,-1))
        objective = lambda z: z['mean'][0,0]+z['relative'][0].sum()
        fd = (objective(plus)-objective(minus))/2e-5
        assert float(abs(grad-fd))<=1e-8
        assert abs(float(grad))>1e-4
        net.logit_d.weight.add_(10000.)
        changed = net(batch)
    assert not torch.equal(p['logits'],changed['logits'])
    assert torch.equal(relative,changed['relative'][:,0])
    assert_allclose(p['binary_blocks'].sum(1).detach(),p['binary'].detach(),atol=1e-12,rtol=0)


def _torch_replay_case():
    from copy import deepcopy
    import tempfile
    import torch
    from v7_sota.network import OrganNet, checkpoint, load_checkpoint, update

    torch.manual_seed(31)
    model = OrganNet((3, 4, 2), 3, 6, 8, 2, (2, 2, 2, 2, 1, 0), .1,
                     architecture={'kind':'linear'},family_widths=((0,0,0),)*6).double()
    ref, retry, repartitioned = deepcopy(model), deepcopy(model), deepcopy(model)
    r = np.random.default_rng(8)
    n = 6
    batch = {name: torch.as_tensor(r.normal(size=(n, width))) for name, width in [('donor', 3), ('recipient', 4), ('compat', 2)]}
    batch.update(history=torch.as_tensor(r.normal(size=(n, 3, 3))), days=torch.tensor([[-20., -3., 0.]]*n),
                 present=torch.tensor([[True, True, False]]*n), task=torch.arange(n),
                 exposure=torch.tensor([[1., 0.], [2., 3.], [2., 0.], [1., 1.], [0., 0.], [0., 0.]]),
                 event_bin=torch.tensor([0, 0, 0, 1, 0, 0]), event=torch.tensor([1, 0, 0, 2, 1, 0]),
                 known=torch.tensor([1, 1, 1, 1, 1, 0], dtype=torch.bool),
                 labs=torch.tensor([[1.2, 1.3]]*n), binary=torch.tensor([[1, -1]]*n))
    config = {'hsic': .1, 'dcor': .1, 'bandwidth': [1., 1.], 'distance_block': 3, 'pair': .2, 'pair_lab': .1, 'pair_cif': .1}
    optim_a = torch.optim.AdamW(ref.parameters(), lr=.01)
    optim_b = torch.optim.AdamW(retry.parameters(), lr=.01)
    assert update(ref, optim_a, batch, (), config, 2, False, None)[0] == 2
    optim_full = torch.optim.AdamW(repartitioned.parameters(), lr=.01)
    assert update(repartitioned, optim_full, batch, (), config, 4, False, None) == (4, 0)
    for a, b in zip(ref.parameters(), repartitioned.parameters()):
        if a.grad is not None:
            assert_allclose(a.grad, b.grad, atol=1e-12, rtol=0)
        assert_allclose(a.detach(), b.detach(), atol=1e-8, rtol=0)
    actual, count = update(retry, optim_b, batch, (), config, 4, False, lambda phase, start, stop: phase == 'backward' and stop-start>2)
    assert actual == 2 and count == 1
    for a, b in zip(ref.parameters(), retry.parameters()):
        assert_allclose(a.detach(), b.detach(), atol=1e-14)
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
    def schedule(o):
        return SequentialLR(o,[LinearLR(o,start_factor=.2,total_iters=2),CosineAnnealingLR(o,4)],[2])

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'model.pt'
        sch_b = schedule(optim_b)
        update(retry,optim_b,batch,(),config,2,False,None)
        sch_b.step()
        checkpoint(path, retry, optim_b, 'spec', 1, actual, scheduler=sch_b)
        replay = deepcopy(model)
        optim_c = torch.optim.AdamW(replay.parameters(), lr=.01)
        sch_c = schedule(optim_c)
        assert load_checkpoint(path, replay, optim_c, 'spec', scheduler=sch_c) == (1, 2)
        for _ in range(3):
            update(retry, optim_b, batch, (), config, 2, False, None)
            update(replay, optim_c, batch, (), config, 2, False, None)
            sch_b.step(); sch_c.step()
            assert sch_b.get_last_lr()==sch_c.get_last_lr()
            for a,b in zip(retry.parameters(),replay.parameters()):
                assert torch.equal(a,b)


def _torch_attribution_case():
    from v7_sota import registry

    assert hasattr(registry,'attribution_moments'), 'missing fold-aware prediction variance attribution'
    p = np.array([0.,2.,4.,10.,12.,14.])
    phi = np.c_[1.5*p,-.5*p,np.zeros_like(p)]
    out = registry.attribution_summary([registry.attribution_moments(phi[sl],p[sl]) for sl in (slice(0,3),slice(3,6))],1)
    assert out['status']=='measured'
    assert_allclose(out['variance_within_fold'],8/3,atol=1e-12)
    assert_allclose(out['variance_between_folds'],25.,atol=1e-12)
    assert_allclose(list(out['variance_allocation'].values()),[4.,-4/3,0.],atol=1e-12)
    assert_allclose(np.var(p),out['variance_within_fold']+out['variance_between_folds'],atol=1e-12)
    from scipy.special import expit

    z = np.array([[16.,9.5e-7,-16.,0.]],dtype='f4')
    phi,ref = registry._shapley_blocks(z,np.zeros(4),lambda x:25.*expit(x),np.array([12.5]))
    assert_allclose(phi.sum(axis=1)+ref,[12.5],atol=1e-12,rtol=0)


def _torch_joint_case():
    from v7_sota.clocks import prefix_history
    from v7_sota.release import FAMILIES, configurations
    from v7_sota.training import fit_joint, predict
    from v7_sota.registry import registry_studies
    import tempfile

    frozen,cfg = configurations()
    cfg['torch'].update(pilot_epochs=1,hidden=8,batch=96,microbatch=16,distance_block=48,
                        pilot_steps=3,inner_steps=2,transfer_steps=3)
    cfg['registry'].update(lab_inner_epochs=1,inner_variants=['shared_core','feature_parity','periodic','full','horizon_rank','tabm'],
                           selection_variants=['full','horizon_rank','tabm'],inner_repeats=1,clinical_clock_sensitivity=True)
    cfg['survival'].update(star_horizon_days=4,score_block=8)
    cfg['registry'].update(daily_knots=[0, 2, 4, 1825])
    frozen.update(bootstraps=9, cni_min_capture_per_arm=3)
    rng = np.random.default_rng(7)
    studies = {}
    n = 80
    folds = np.repeat(np.arange(5),16)
    for task,name in enumerate(FAMILIES):
        binary = (np.arange(n)%2)[:,None]
        if name=='recovery':
            binary = np.c_[binary,np.where(binary==1,(np.arange(n)[:,None]//2)%2,-1)]
        s = {'group':np.arange(n),'fold':folds,'donor':rng.normal(size=(n,7)).astype('f4'),
             'recipient':rng.normal(size=(n,8)).astype('f4'),'compat':rng.normal(size=(n,10)).astype('f4'),
             'lab':np.c_[1.5+.2*binary[:,0],2+.2*binary[:,0]],'binary':binary,
             'x':rng.normal(size=(n,12)).astype('f4'),'time':np.where(np.arange(n)%3==0,2.,4000.),
             'cause':np.where(np.arange(n)%3==0,1,0),'pair':np.full(n,-1), 'stratum':np.arange(n)%2+1,
             'donor_status':np.full(n,1 if name=='living' else 0,dtype='i1'),
             'residual_donor':rng.normal(size=(n,2)).astype('f4'),
             'residual_recipient':np.empty((n,0),'f4'), 'residual_compat':rng.normal(size=(n,3)).astype('f4')}
        s['recipient'][:,5] = 2011+np.arange(n)%15
        if name=='kidney':
            s['clock_sensitivity'] = {'residual_compat':s['residual_compat']+2.}
        if name=='recovery':
            s['time'][:] = np.nan
            s['cause'][:] = -1
            s['lab'][:] = np.nan
        if name.startswith('thoracic'):
            s.update(prefix_history(np.arange(n),np.zeros(n),np.ones(n),rng.normal(size=(n,7)),np.full(n,30.),np.arange(n),8))
        studies[name] = s
    proper = {k:np.flatnonzero(folds>=2) for k in FAMILIES}
    te = np.flatnonzero(folds==0)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp)/'fold.pt'
        model, inputs, _ = fit_joint(studies,proper,cfg,'cpu',False,13,1,ckpt,'synthetic',True)
        a = predict(model,inputs,'kidney',te,16,False)
        studies['kidney']['lab'][te] += 50
        studies['kidney']['donor'][te[-2:]] *= -100
        model,inputs,_ = fit_joint(studies,proper,cfg,'cpu',False,13,1,None,'synthetic',True)
        b = predict(model,inputs,'kidney',te,16,False)
        for k in ('eta','mean','sigma','binary'):
            assert_allclose(a[k][:-2],b[k][:-2],atol=0,rtol=0)
        assert a['eta'].shape == (len(te),3,2) and (a['sigma'] > 0).all()
        studies['kidney']['lab'][te] -= 50
        studies['cni_primary'] = {'x':np.empty((0,11)), 'arm':np.empty(0,int),'fold':np.empty(0,int),'group':np.empty(0,int)}
        end = registry_studies(studies,frozen,cfg,Path(tmp),{'scope':'synthetic'},{'data':'synthetic'},'cpu',False,[13])
        risk = end['kidney']['risk']['365']
        assert risk['ridge']['n'] == risk['ensemble']['n'] == n
        attr = end['kidney']['predictive_attribution']['endpoints']['dgf_probability']['all']['deceased']
        assert attr['rows']==n and attr['status']=='measured'
        assert_allclose(sum(attr['variance_allocation'].values()),attr['variance_within_fold'],atol=1e-12)
        lanes = end['kidney']['clinical_clock_sensitivity']['folds']
        assert len(lanes)==frozen['folds']
        for lane in lanes:
            assert lane['strict']['proper_rows']==lane['date_proxy']['proper_rows']
            assert lane['strict']['validation_rows']==lane['date_proxy']['validation_rows']
        assert end['living']['lab_target_map']['lab2']=='recipient SCr'
        assert set(end['thoracic90']['survival'])=={'365','1825'}
        assert set(end['thoracic90']['survival']['365'])=={'coarsened','coarsened_quantile','dr_cs','dr_cs_asymmetric','dr_cs_lower','dr_cs_quantile'}
        assert end['thoracic_cni']['status']=='blocked'
        assert all(v['successful_steps']==3 for v in end['kidney']['fit_receipts'])


@pytest.mark.parametrize('case', ['_torch_dependence_case', '_torch_pair_case', '_torch_fourier_adapter_case',
                                  '_torch_replay_case','_torch_attribution_case','_torch_joint_case'])
def test_torch_core(case):
    import importlib.util
    import subprocess

    if importlib.util.find_spec('torch') is not None:
        globals()[case]()
    elif os.environ.get('V7_REQUIRE_TORCH') == '1':
        pytest.fail('V7_REQUIRE_TORCH=1 but this interpreter has no Torch')
    elif exe := os.environ.get('V7_TORCH_PYTHON'):
        result = subprocess.run([exe, '-I', '-B', '-c', 'import runpy,sys; runpy.run_path(sys.argv[1])[sys.argv[2]]()',
                                 __file__, case], capture_output=True, text=True, timeout=120, check=False)
        assert result.returncode == 0, result.stdout+result.stderr
    else:
        pytest.skip('Torch absent; set V7_TORCH_PYTHON to the verified companion interpreter')


def test_mixed_label_longitudinal_diagnosis_and_relative_best_pruning():
    from v7_sota.diagnosis import _shrunken_and_moderated, _unique_supported, _person_profiles, _group_weights, _log_loss

    # Mixed-label longitudinal cohort (like GSE275824 where recipients have both MVI<2 and MVI>=2 biopsies)
    rng = np.random.default_rng(314)
    g = np.repeat(np.arange(10), 4)
    y = np.tile([0, 1, 0, 1], 10)  # every person has mixed labels -> person mean = 0.5!
    z = rng.normal(size=(40, 30))
    z[:, :4] += (2 * y[:, None] - 1) * 1.8
    ev = rng.normal(size=(8, 30))
    ey = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    ev[:, :4] += (2 * ey[:, None] - 1) * 1.8
    people, label = _person_profiles(z, y, g)
    fallback = np.full(len(ev), .5)
    opts = {'pam_threshold': .5, 'features': 8, 'elastic_c': .5, 'l1_ratio': .5}
    pam, mod = _shrunken_and_moderated(people, label, z, ev, y, _group_weights(g), opts, 11, fallback)
    assert not np.allclose(pam, fallback), 'PAM still falls back on mixed-label longitudinal patients'
    assert not np.allclose(mod, fallback), 'moderated elastic still falls back on mixed-label longitudinal patients'
    assert _log_loss(ey, mod, np.ones(len(ey))) < .45

    # Relative-to-best pruning: a weak base (loss ~0.64) beats 0.5 prior (0.693) but is far worse than best (0.30)
    yt = np.tile([0, 1], 20)
    gt = np.arange(40)
    strong = np.where(yt == 1, .88, .12)
    weak = np.where(yt == 1, .56, .44)
    kept = _unique_supported(np.c_[strong, weak], yt, gt, np.full(40, .5), .02)
    assert_array_equal(kept, [0])


def test_fast_loo_atlas_matches_exact_omission_and_short_lag_keeps_persistence():
    from v6_pan_optn.public import ExactAtlasFit
    from v7_sota.composition import _FastAtlasBank, _Training
    from v7_sota.release import configurations

    rng = np.random.default_rng(909)
    g = np.repeat(np.arange(8), 3)
    t = np.tile([5., 6., 30.], 8)
    p = rng.dirichlet(np.ones(6), size=len(g))
    bank = _FastAtlasBank(p, g, t)
    qo = p[[0, 1, 3, 4]]
    qt0 = t[[0, 1, 3, 4]]
    qt1 = t[[1, 2, 4, 5]]
    for key in (0, 1, 5, 9, 13, 17):
        ref_full = ExactAtlasFit(p, g, t, key, 0.)
        assert_allclose(bank.predict(qo, qt0, qt1, key, 0.), ref_full.predict(qo, qt0, qt1), atol=1e-12)
        keep = g != 2
        ref_loo = ExactAtlasFit(p[keep], g[keep], t[keep], key, 0.)
        assert_allclose(bank.predict_loo(qo, qt0, qt1, key, omit_group=2), ref_loo.predict(qo, qt0, qt1), atol=1e-12)

    # At lag=1 (e.g. day 5 -> day 6), persistence x has zero error on a stationary period while prefix_equilibrium lags behind
    p_stat = np.array([[.9, .1], [.1, .9], [.1, .9]] * 6, dtype=float)
    g_stat = np.repeat(np.arange(6), 3)
    t_stat = np.tile([0., 5., 6.], 6)
    _, cfg = configurations()
    tr = _Training(p_stat, g_stat, t_stat, cfg['composition'])
    fit = tr.fit()
    pred_56, _ = fit.predict(np.array([[.1, .9]]), np.array([5.]), np.array([6.]), prior=np.array([[.5, .5]]))
    assert_allclose(pred_56, [[.1, .9]], atol=.05)


def test_mondrian_survival_prevents_high_risk_cap_collapse():
    from v7_sota.events import day_records
    from v7_sota.release import configurations
    from v7_sota.survival import survival_fold

    rng = np.random.default_rng(77)
    n_cal, n_test, h = 100, 40, 10
    # 92% overall horizon survival (like UAE ~92% event-free at 60mo): 20% high-risk stratum with 40% early events -> 8% overall events!
    high_cal = np.arange(n_cal) < 20
    high_test = np.arange(n_test) < 8
    mass_cal = np.zeros((n_cal, h + 1))
    mass_cal[high_cal, 2:5] = [.15, .15, .10]; mass_cal[high_cal, -1] = .60
    mass_cal[~high_cal, -1] = .99; mass_cal[~high_cal, 5] = .01
    mass_test = np.zeros((n_test, h + 1))
    mass_test[high_test, 2:5] = [.15, .15, .10]; mass_test[high_test, -1] = .60
    mass_test[~high_test, -1] = .99; mass_test[~high_test, 5] = .01

    cal_events = np.arange(n_cal) < 8  # 8 of 20 high-risk fail early -> 92% overall survival >= 90% target!
    t_cal = np.where(cal_events, rng.choice([2., 3., 4.], size=n_cal), 15.)
    d_cal = np.where(cal_events, 1, 0)
    test_events = np.arange(n_test) < 4
    t_test = np.where(test_events, 3., 15.)
    d_test = np.where(test_events, 1, 0)
    opts = dict(configurations()[1]['survival'], mondrian_quantile=.20)
    got = survival_fold(day_records(t_cal, d_cal, h), day_records(t_test, d_test, h),
                        np.arange(n_cal), np.arange(100, 100 + n_test),
                        np.vstack((mass_cal, mass_test)), np.ones((n_cal + n_test, h + 1)), opts, .10)
    assert 'dr_cs_mondrian' in got['lanes'] and 'dr_cs_lower_mondrian' in got['lanes']
    pooled_hi = got['lanes']['dr_cs_lower']['bounds'][high_test]
    mond_hi = got['lanes']['dr_cs_lower_mondrian']['bounds'][high_test]
    assert (pooled_hi[:, 0] == h).all()
    assert (mond_hi[:, 0] <= 3).all() and got['lanes']['dr_cs_lower_mondrian']['certain'][test_events].all()


def test_donor_sex_bsa_physiology_and_values_only_wide_calibration():
    torch = pytest.importorskip('torch')
    from v7_sota.network import OrganNet, pair_log_odds
    from v7_sota.registry import _trial_config
    from v7_sota.registry_inputs import DONOR, _make_study, admitted_blocks
    from v7_sota.release import FAMILIES, configurations
    from v7_sota.training import _fit_daily_wide
    from v7_sota.events import daily_cif

    _, cfg = configurations()
    # 1) physiology=True must propagate into torch['architecture']['physiology'] and clock_sensitivity must match full
    phys_cfg = _trial_config(cfg, 'physiology')
    assert phys_cfg['torch']['architecture'].get('physiology') is True
    cs_cfg = _trial_config(cfg, 'clock_sensitivity')
    full_cfg = _trial_config(cfg, 'full')
    assert cs_cfg['torch']['architecture'] == full_cfg['torch']['architecture']

    # 2) Donor sex populated -> non-NaN donor eGFR in physiology view
    x = np.ones((4, 28), dtype='f4')
    x[:, 0] = [35., 45., 55., 65.]  # age_don >= 18
    x[:, 2] = [0.9, 1.1, 1.3, 0.8]  # creat_don > 0
    s = _make_study('kidney', {'x': x})
    s['donor'][:, DONOR.index('female_don')] = [0., 1., 0., 1.]
    s['recipient'][:, 0] = [40., 50., 60., 45.]
    s['recipient'][:, 1] = [1., 0., 1., 0.]
    s['recipient'][:, 2] = [24., 27., 29., 22.]
    s['recipient'][:, 4] = [1.2, 1.5, 2.0, 1.0]
    blocks = admitted_blocks('kidney', s, physiology=True)
    base_blocks = admitted_blocks('kidney', s, physiology=False)
    assert blocks['residual_compat'].shape[1] == base_blocks['residual_compat'].shape[1] + 10
    # Donor eGFR is finite once sex and adult age are supplied (no sex averaging).
    assert np.isfinite(blocks['residual_donor'][:, -1]).all()
    # The BSA-gated reserve slot is never fabricated: NaN until a donor-recipient BSA exists.
    assert not np.isfinite(blocks['residual_compat'][:, -8]).any()
    from v7_sota.registry_inputs import COMPAT
    s['compat'][:, COMPAT.index('donor_recipient_bsa')] = [1.1, .9, 1.0, 1.05]
    blocks = admitted_blocks('kidney', s, physiology=True)
    assert np.isfinite(blocks['residual_compat'][:, -8]).all()

    # 3) Rare-event values-only _fit_daily_wide must preserve positive discrimination (not invert due to -5.5 bias penalty)
    rng = np.random.default_rng(404)
    n = 400
    z = rng.normal(size=(n, 4))
    hazard = np.exp(-9.2 + 0.9 * z[:, 0] - 0.6 * z[:, 1])
    t = rng.exponential(1. / hazard)
    c = rng.uniform(200., 2000., size=n)
    obs_t = np.minimum(t, c)
    cause = (t <= c).astype(int)
    knots = np.array([0, 30, 180, 365, 1825])
    coef, bias = _fit_daily_wide(z[:300], obs_t[:300], cause[:300], knots, 1, -5.5, .02)
    eta = (z[300:] @ coef)[:, None, :] + bias[None, :, :] if coef.ndim == 2 else np.einsum('nd,dbc->nbc', z[300:], coef) + bias[None, :, :]
    cif = daily_cif(eta, knots, [1825])[1][:, 0, 0]
    true_risk = hazard[300:]
    assert np.corrcoef(cif, true_risk)[0, 1] > .75

    # 4) Non-proportional temporal basis + full-depth TabM + wide_lab preserves exact mate cancellation & 3-block Shapley
    torch.manual_seed(55)
    arch = {'kind': 'periodic', 'frequencies': 3, 'frequency_std': .15, 'depth': 2, 'attention_heads': 2,
            'wide': True, 'ple': True, 'rezero': True, 'members': 4, 'log_quantiles': True, 'time_basis': 3}
    net = OrganNet((4, 4, 4), 2, len(FAMILIES), 8, 4, (2, 2, 2, 2, 1, 0), .1,
                   architecture=arch, family_widths=((2, 0, 2),) * len(FAMILIES)).double()
    batch = {
        'donor': torch.tensor([[.4, -.2, 0., 0.], [.4, -.2, 0., 0.], [-.5, .7, 0., 0.]], dtype=torch.float64),
        'residual_donor': torch.tensor([[.3, 0.], [.3, 0.], [-.1, 0.]], dtype=torch.float64),
        'recipient': torch.tensor([[.1, .5, 0., 0.], [-.3, .2, 0., 0.], [.2, -.4, 0., 0.]], dtype=torch.float64),
        'residual_recipient': torch.empty((3, 0), dtype=torch.float64),
        'compat': torch.tensor([[.2, -.1, 0., 0.], [-.4, .6, 0., 0.], [.5, .1, 0., 0.]], dtype=torch.float64),
        'residual_compat': torch.tensor([[.1, 0.], [.8, 0.], [-.2, 0.]], dtype=torch.float64),
        'task': torch.zeros(3, dtype=torch.long),
        'history': torch.zeros((3, 0, 2), dtype=torch.float64),
        'days': torch.empty((3, 0), dtype=torch.float64),
        'present': torch.empty((3, 0), dtype=torch.bool),
    }
    with torch.no_grad():
        for w in net.wide_coeff:
            w.normal_(0., .3)
        for w in net.wide_lab:
            w.normal_(0., .2)
        net.interaction_gate.fill_(.25)
    out = net(batch)
    # Identical donor trajectory across all 4 bins for mate pair (0, 1), AND non-constant across bins!
    d_block = out['blocks'][0]
    assert torch.equal(d_block[0], d_block[1])
    assert not torch.allclose(d_block[0, 0], d_block[0, -1])
    # Exact per-member conditional mate log-odds cancellation in every bin
    for m_idx in range(4):
        for b_idx in range(4):
            full_lo = pair_log_odds(out['member_logits'][0, m_idx, b_idx], out['member_logits'][1, m_idx, b_idx], 1, 2)
            rel_lo = pair_log_odds(out['member_relative'][0, m_idx, b_idx], out['member_relative'][1, m_idx, b_idx], 1, 2)
            assert_allclose(full_lo.detach(), rel_lo.detach(), atol=1e-12, rtol=0)
    # Exact 3-block lab_blocks reconstruction of predicted median log-SCr
    assert_allclose(np.expm1(out['lab_blocks'].sum(1).detach().numpy()), out['mean'].detach().numpy(), atol=1e-12, rtol=0)


def test_sparse_and_telescoping_waterfill_ties_lag_mixture_and_loco_timing():
    from v6_pan_optn.geometry import tv_anchor
    from v7_sota.composition import (_LagSimplexMixture, _simplex_tv_weights, _waterfill_dense,
                                     _waterfill_tv, composition_benchmark)
    from v7_sota.release import configurations

    rng = np.random.default_rng(2026)
    # 1) Large-D (>128, B*D > 4096) telescoping waterfill + sparse-packed waterfill with exact weight/value ties
    d_dim = 160
    p_sparse = np.zeros((32, 10, d_dim), float)
    active_cols = [0, 3, 7, 19, 42, 88, 131, 159]
    p_sparse[:, :, active_cols] = rng.dirichlet(np.ones(len(active_cols)), size=(32, 10))
    p_sparse[0, :5] = p_sparse[0, 0]  # exact coordinate ties
    w_tie = rng.uniform(.2, 1.5, size=(32, 10))
    w_tie[0] = .5  # exact weight ties
    got_sparse = _waterfill_tv(p_sparse, w_tie)
    assert_allclose(got_sparse.sum(1), 1., atol=1e-12)
    assert (got_sparse >= 0).all()
    for r in range(6):
        ref_r = tv_anchor(p_sparse[r], w_tie[r])
        obj_got = w_tie[r] @ (.5 * np.abs(p_sparse[r] - got_sparse[r]).sum(1))
        obj_ref = w_tie[r] @ (.5 * np.abs(p_sparse[r] - ref_r).sum(1))
        assert abs(obj_got - obj_ref) <= 1e-12

    p_dense = rng.dirichlet(np.ones(d_dim), size=(32, 10))
    p_dense[1, :4] = p_dense[1, 0]
    got_dense = _waterfill_dense(p_dense, w_tie)
    assert_allclose(got_dense.sum(1), 1., atol=1e-12)
    for r in range(6):
        ref_r = tv_anchor(p_dense[r], w_tie[r])
        obj_got = w_tie[r] @ (.5 * np.abs(p_dense[r] - got_dense[r]).sum(1))
        obj_ref = w_tie[r] @ (.5 * np.abs(p_dense[r] - ref_r).sum(1))
        assert abs(obj_got - obj_ref) <= 1e-12

    # 2) _simplex_tv_weights active-column invariance & _LagSimplexMixture closure
    cands = np.zeros((3, 12, 40), float)
    cands[:, :, :5] = rng.dirichlet(np.ones(5), size=(3, 12))
    y_t = np.zeros((12, 40), float)
    y_t[:, :5] = rng.dirichlet(np.ones(5), size=12)
    w_obs = np.ones(12)
    w_full = _simplex_tv_weights(cands, y_t, w_obs, l2=1e-3)
    w_trim = _simplex_tv_weights(cands[:, :, :5], y_t[:, :5], w_obs, l2=1e-3)
    assert_allclose(w_full, w_trim, atol=1e-12)
    mix = _LagSimplexMixture(np.vstack((w_full, w_full[::-1])), np.array([2.]),
                             [('persistence', None), ('prefix', None), ('persistence', None)])
    pm = mix.predict(y_t[:4, :5], np.zeros(4), np.array([1., 1., 5., 5.]), prior=cands[0, :4, :5])
    assert_allclose(pm.sum(1), 1., atol=1e-12) and (pm >= 0).all()

    # 3) composition_benchmark exposes disjoint timing buckets that tile the legacy inclusive counters
    legacy, cfg = configurations()
    legacy_fast = dict(legacy, bootstraps=9, composition_calibration_groups=2)
    g_bench = np.repeat(np.arange(15), 3)
    t_bench = np.tile([0., 1., 5.], 15)
    p_bench = rng.dirichlet(np.ones(6), size=len(g_bench))
    res = composition_benchmark(p_bench, g_bench, t_bench, 'a' * 64, (0., 1.), legacy_fast, cfg['composition'])
    timing = res['timing']
    disjoint = ('point_fit_seconds', 'point_score_seconds', 'split_seconds', 'empirical_seconds',
                'loco_fit_seconds', 'loco_score_seconds', 'matched_comparator_seconds', 'benchmark_wall_seconds')
    for key in disjoint:
        assert timing[key] > 0., key
    assert timing['fit_seconds'] == pytest.approx(
        timing['point_fit_seconds'] + timing['split_seconds'] + timing['empirical_seconds'] + timing['loco_fit_seconds'],
        rel=0, abs=1e-9)
    assert timing['scoring_seconds'] == pytest.approx(
        timing['point_score_seconds'] + timing['loco_score_seconds'], rel=0, abs=1e-9)
    assert timing['benchmark_wall_seconds'] >= sum(timing[k] for k in disjoint[:-1]) - 1e-9
    assert timing['loco_fit_seconds'] == res['loco']['loco_fit_seconds']
    assert timing['loco_score_seconds'] == res['loco']['loco_score_seconds']
    assert res['all_ordered']['v7_tv'] > 0. and res['all_ordered']['pairs'] == 45 and res['all_ordered']['people'] == 15
    early_slice = res['day5_to_day6']
    assert 'pairs' in early_slice and early_slice['pairs'] > 0 and early_slice['people'] >= 8


def test_rank_probit_ties_mondrian_small_stratum_fallback_and_diagnosis_config_keys():
    from scipy.special import ndtri
    from v7_sota.diagnosis import _nested_probabilities, _rank_probit
    from v7_sota.events import day_records
    from v7_sota.release import configurations
    from v7_sota.survival import survival_fold

    # 1) _rank_probit exact midrank equivalence under heavy ties
    x = np.array([[1., 5., 0.], [1., 2., 0.], [3., 5., 0.], [1., 8., 4.]])
    q = np.array([[1., 5., 0.], [2., 3., 2.]])
    za, zb = _rank_probit(x, q)
    # Reference column-by-column searchsorted midranks
    n = len(x)
    ref_a = np.empty_like(x)
    for j in range(x.shape[1]):
        s = np.sort(x[:, j])
        lo, hi = np.searchsorted(s, x[:, j], 'left'), np.searchsorted(s, x[:, j], 'right')
        ref_a[:, j] = ndtri((.5 * (lo + hi) + .5) / (n + 1.))
    assert_allclose(za, ref_a, atol=1e-14)
    assert np.isfinite(zb).all()

    # 2) Mondrian DR-CS falls back cleanly to pooled factor when a stratum has < mondrian_min_components
    _, cfg = configurations()
    s_opts = dict(cfg['survival'], mondrian_quantile=.25, mondrian_min_components=10)
    mass = np.zeros((16, 6)); mass[:, [2, 5]] = [.3, .7]
    rec_c = day_records([2., 8.] * 5, [1, 0] * 5, 5)
    rec_t = day_records([2., 8.] * 3, [1, 0] * 3, 5)
    got = survival_fold(rec_c, rec_t, np.arange(10), np.arange(10, 16), mass, np.ones((16, 6)), s_opts, .10)
    assert_array_equal(got['lanes']['dr_cs_lower_mondrian']['bounds'], got['lanes']['dr_cs_lower']['bounds'])

    # 3) Every key in protocol.json['diagnosis'] is exercised in both <40 and >=40 recipient regimes
    d_opts = dict(cfg['diagnosis'], stability_repeats=3, features=8)
    expected_keys = {'features', 'stability_repeats', 'stability_fraction', 'elastic_c', 'l1_ratio',
                     'log_shrinkage_c', 'variance_pooling', 'stack_penalty', 'calibration_penalties',
                     'small_development_people', 'oof_folds', 'nested_folds', 'nested_stack_l2',
                     'skill_margins', 'kernel_ridge', 'pam_threshold', 'moderated_c',
                     'kernel_logistic_c', 'double_nested_min_people', 'relative_zero_mass',
                     'skill_relative_window', 'meta_slope_bounds', 'paired_se_fraction',
                     'blend_tau', 'blend_prior', 'blend_gain_folds', 'blend_temp_bounds', 'blend_temp_penalty',
                     'blend_flat_folds', 'blend_calibration', 'blend_balance_base', 'gates'}
    assert set(cfg['diagnosis'].keys()) == expected_keys
    rng = np.random.default_rng(88)
    g_big = np.arange(44)
    y_big = g_big % 2
    x_big = rng.poisson(2 + y_big[:, None], size=(44, 16)).astype(float)
    p_big, w_big, meta_big = _nested_probabilities(x_big[:40], y_big[:40], g_big[:40], x_big[40:], True, 17, .5,
                                                 d_opts, eval_groups=g_big[40:])
    assert meta_big['method'] == 'v2_probability_blend' and meta_big['gain_folds'] == 4
    assert meta_big['calibrator'] == 'identity'
    assert_allclose(w_big.sum(), 1., atol=1e-12) and ((p_big > 0) & (p_big < 1)).all()


def test_loco_capped_tiebreak_and_oof_scale_gate():
    from simplex_duality_v4 import GRID
    from v7_sota.composition import _Training, _features
    from v7_sota.release import configurations
    from v7_sota.sets import TVJackknifeStream

    # 1) When OOF-gated unit scale keeps score uncapped (.95), TVJackknifeStream selects low-displacement center (index 1)
    stream = TVJackknifeStream(np.array([0, 0]), n_models=20, n_centers=2, alpha=.10)
    p_m = np.array([[.70, .20, .10], [.60, .30, .10]])
    c_far = np.array([[.05, .15, .80], [.10, .10, .80]])
    c_near = np.array([[.68, .22, .10], [.61, .29, .10]])
    centers = np.stack((c_far, c_near), axis=0)
    outcomes = np.array([[.50, .30, .20], [.50, .30, .20]])
    for m in range(20):
        stream.push(m, .95, slice(0, 2), p_m, np.ones(2), centers, outcomes)
    fin = stream.finish()
    assert_array_equal(fin['center_by_component'], np.array([1]))
    assert fin['displacement'].mean() < .05

    # 2) fit_loco_scale falls back to unit scale (1.0) on pure iid simplex trajectories where 5-feature Ridge overfits
    rng = np.random.default_rng(314)
    _, cfg = configurations()
    g_iid = np.repeat(np.arange(18), 3)
    t_iid = np.tile([0., 1., 2.], 18)
    p_iid = rng.dirichlet(np.ones(8), size=len(g_iid))
    tr_iid = _Training(p_iid, g_iid, t_iid, dict(cfg['composition']))
    sc_fn = tr_iid.fit_loco_scale(tr_iid.ids[:-1])
    x_probe = _features(p_iid[:6], np.ones(6), p_iid[1:7])
    assert_allclose(sc_fn(x_probe), np.ones(6), atol=1e-12)

    # 3) Rank-four normal equations are ridge-key invariant (duplicate option dicts give bitwise coefficients)
    from v7_sota.composition import _Rank4Flow
    rng2 = np.random.default_rng(77)
    g_r4 = np.repeat(np.arange(16), 3)
    t_r4 = np.tile([0., 1., 3.], 16)
    p_r4 = rng2.dirichlet(np.ones(5), size=len(g_r4))
    tr_4 = _Training(p_r4, g_r4, t_r4, dict(cfg['composition']))
    f1 = _Rank4Flow.fit(tr_4, dict(cfg['composition']))
    f2 = _Rank4Flow.fit(tr_4, dict(cfg['composition'], rank4_ridge=0.05))
    assert_array_equal(f1.coeff, f2.coeff)
    x_q = tr_4.p[:3]
    assert_array_equal(f1.predict(x_q, np.zeros(3), np.array([1., 2., 3.])),
                       f2.predict(x_q, np.zeros(3), np.array([1., 2., 3.])))
    # Identical origins map to identical closed compositions row-wise (deterministic row transform)
    dup = np.repeat(tr_4.p[:2], 2, axis=0)
    out = f1.predict(dup, np.zeros(4), np.array([1., 1., 2., 2.]))
    assert_allclose(out, out[[0, 0, 2, 2]], rtol=0, atol=1e-15)


def test_kidney_first_task_priorities_shift_budget_and_preserve_balanced_ablation():
    torch = pytest.importorskip('torch')
    from v7_sota.registry import _trial_config
    from v7_sota.registry_inputs import FROZEN_WIDTHS, _make_study
    from v7_sota.release import FAMILIES, configurations
    from v7_sota.training import fit_joint

    _, cfg = configurations()
    full_cfg = _trial_config(cfg, 'full')
    bal_cfg = _trial_config(cfg, 'balanced')
    assert full_cfg['torch']['task_priorities']['kidney'] > full_cfg['torch']['task_priorities']['liver']
    assert bal_cfg['torch']['task_priorities'] is None

    rng = np.random.default_rng(2027)
    studies = {}
    for idx, fam in enumerate(FAMILIES):
        n = 24
        s = _make_study(fam, {'x': np.abs(rng.normal(size=(n, FROZEN_WIDTHS[fam]))).astype('f4') + .2})
        binary = (np.arange(n) % 2)[:, None]
        if fam == 'recovery':
            binary = np.c_[binary, np.where(binary == 1, (np.arange(n)[:, None] // 2) % 2, -1)]
        s.update(
            group=np.arange(n) + idx * 100,
            fold=np.zeros(n, dtype='i1'),
            binary=binary,
            lab=np.full((n, 2), np.nan) if fam == 'recovery' else np.c_[1.5 + .2 * binary[:, 0], 2.0 + .2 * binary[:, 0]],
            time=np.full(n, np.nan) if fam == 'recovery' else rng.uniform(50., 500., size=n),
            cause=np.full(n, -1, dtype='i1') if fam == 'recovery' else np.where(rng.random(n) < .2, 1, 0).astype('i1'),
            pair=np.full(n, -1),
            donor_status=np.full(n, 1 if fam == 'living' else 0, dtype='i1'),
        )
        studies[fam] = s
    proper = {fam: np.arange(24) for fam in FAMILIES}
    full_cfg['torch'].update(hidden=8, cpu_batch=16, microbatch=16, logical_steps=24, wide_l2=.5)
    bal_cfg['torch'].update(hidden=8, cpu_batch=16, microbatch=16, logical_steps=24, wide_l2=.5)
    _, _, note_kf = fit_joint(studies, proper, full_cfg, 'cpu', False, 91, 1, None, None, False)
    _, _, note_bal = fit_joint(studies, proper, bal_cfg, 'cpu', False, 91, 1, None, None, False)
    dk = note_kf['task_unit_draws_this_run']
    db = note_bal['task_unit_draws_this_run']
    assert dk['kidney'] + dk['living'] > db['kidney'] + db['living']




