import importlib
import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


def module(name):
    try:
        return importlib.import_module(f"v5_frontier.{name}")
    except ModuleNotFoundError as err:
        if err.name in {"v5_frontier", f"v5_frontier.{name}"}:
            pytest.fail(f"missing v5 kernel: {name}", pytrace=False)
        raise


def test_future_measurement_and_delayed_availability_do_not_change_history():
    m = module("contracts")
    base = m.history(np.array([[1., np.nan], [2., 3.]]), [1, 2], [3, 2], 4)
    with_future = m.history(np.array([[70., 80.], [1., np.nan], [2., 3.], [40., 50.]]),
                            [5, 1, 2, 3], [4, 3, 2, 6], 4)
    scaler = m.Scaler.fit([base.x])
    a = m.pack([base], scaler)
    b = m.pack([with_future], scaler)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(with_future.available, [2, 3])
    np.testing.assert_array_equal(scaler.center, [1.5, 3])
    assert a[0][0, 1, -1] == 0


def test_missing_availability_is_ineligible_and_padding_adds_no_gaps():
    m = module("contracts")
    first = m.history([[1.], [3.]], [1, 2], [1, np.nan], 4)
    second = m.history([[4.], [6.]], [2, 3], [2, 3], 4)
    x, gaps, mask, age = m.pack([first, second], m.Scaler.fit([first.x]))
    np.testing.assert_array_equal(mask, [[True, False], [True, True]])
    np.testing.assert_array_equal(gaps[0], [0, 0])
    np.testing.assert_array_equal(age, [3, 1])
    np.testing.assert_array_equal(x[0, 1], [0, 0])


def test_partition_is_recipient_disjoint_and_repeatable():
    m = module("contracts")
    groups = np.repeat(np.arange(15), 2)
    tr, cal = m.proper_calibration(groups, np.arange(len(groups)), 2, .3)
    m.assert_disjoint(groups, tr, cal)
    np.testing.assert_array_equal(np.sort(np.r_[tr, cal]), np.arange(len(groups)))
    again = m.proper_calibration(groups, np.arange(len(groups)), 2, .3)
    for a, b in zip((tr, cal), again):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="recipient"):
        m.assert_disjoint(groups, [0], [1])


def test_competing_spline_matches_constant_hazards_with_zero_bin():
    m = module("clinical")
    rates = np.array([[[.1, .2], [0., 0.]]])
    s, f = m.curves(rates, [0., 2., 4.], [0., 1., 2., 4.])
    np.testing.assert_allclose(s[0], np.exp(-.3 * np.array([0., 1., 2., 2.])))
    np.testing.assert_allclose(f[0, :, 0], (1 - s[0]) / 3)
    np.testing.assert_allclose(s + f.sum(axis=2), 1., rtol=0, atol=1e-15)
    assert (np.diff(f, axis=1) >= 0).all()


def test_likelihood_cause_and_censor_gradients():
    m = module("clinical")
    rates = np.array([[[.2, .3], [.4, .1]], [[.4, .3], [.2, .1]]])
    args = ([0., 1., 3.], [1., 2.], [2, 0])
    nll, grad = m.hazard_nll(rates, *args)
    np.testing.assert_allclose(nll, [.5 - np.log(.1), 1.])
    for idx in np.ndindex(rates.shape):
        up, down = rates.copy(), rates.copy()
        up[idx] += 1e-6
        down[idx] -= 1e-6
        fd = (m.hazard_nll(up, *args)[0].sum() - m.hazard_nll(down, *args)[0].sum()) / 2e-6
        assert fd == pytest.approx(grad[idx], abs=1e-7)


@pytest.mark.parametrize("value", [0.25, 2.7, 10.])
def test_creatinine_spline_crps_integral_and_gradients(value):
    from scipy.integrate import quad

    m = module("clinical")
    q, p, tail = np.array([[0., 1.25, 2., 5.]]), np.array([0., .3, .7, .95]), np.array([1.2])
    y = np.array([value])
    expected = 0.
    for a, b in itertools.pairwise(sorted(set([*q[0], value, np.inf]))):
        expected += quad(lambda t: (m.spline_cdf(q, p, tail, np.array([t]))[0] - float(t > value))**2, a, b)[0]
    score, grad, tailgrad = m.spline_crps(q, p, tail, y)
    assert score[0] == pytest.approx(expected, abs=1e-10)
    pit = m.spline_cdf(q, p, tail, y)
    np.testing.assert_allclose(m.spline_ppf(q, p, tail, pit), y, atol=1e-12)
    for j in range(1, len(p)):
        up, down = q.copy(), q.copy()
        up[0, j] += 1e-6
        down[0, j] -= 1e-6
        fd = (m.spline_crps(up, p, tail, y)[0] - m.spline_crps(down, p, tail, y)[0]) / 2e-6
        np.testing.assert_allclose(fd, grad[:, j], atol=1e-7, rtol=0)
    fd = (m.spline_crps(q, p, tail + 1e-6, y)[0] - m.spline_crps(q, p, tail - 1e-6, y)[0]) / 2e-6
    np.testing.assert_allclose(fd, tailgrad, atol=1e-7, rtol=0)


def test_weighted_tv_median_attains_independent_lp_and_kkt():
    from scipy.optimize import linprog

    m = module("geometry")
    p = np.array([[.9, .1, 0.], [0., .4, .6], [.2, 0., .8], [.2, .1, .7]])
    w = np.array([1., 2., 1., 1.])
    q, mu = m.tv_median(p, w)
    n, d = p.shape
    z = np.tile(np.eye(d), (n, 1))
    eye = np.eye(n * d)
    objective = np.r_[np.zeros(d), np.repeat(w / 2., d)]
    lp = linprog(objective, A_ub=np.r_[np.c_[z, -eye], np.c_[-z, -eye]],
                 b_ub=np.r_[p.ravel(), -p.ravel()], A_eq=[np.r_[np.ones(d), np.zeros(n*d)]], b_eq=[1.])
    assert lp.success
    assert q.sum() == pytest.approx(1.)
    assert ((w[:, None] / 2.) * abs(p - q)).sum() == pytest.approx(lp.fun, abs=1e-12)
    lo, hi = m.tv_subgradient(p, w, q)
    assert ((q == 0) | (lo <= mu + 1e-13)).all()
    assert ((q == 1) | (hi >= mu - 1e-13)).all()


def test_fisher_rao_teacher_constant_speed_and_tangent():
    m = module("geometry")
    a, b = np.sqrt([[.5, .4, .1], [.2, .1, .7]])
    v = m.sphere_log(a, b)
    assert np.dot(a, v) == pytest.approx(0., abs=1e-14)
    np.testing.assert_allclose(m.sphere_exp(a, v), b, atol=1e-14)
    x = m.slerp(a, b, np.array([[.25], [.5], [.75]]))
    np.testing.assert_allclose(np.square(x).sum(axis=1), 1., atol=1e-14)
    for t, z in zip([.25, .5, .75], x):
        assert np.linalg.norm(m.sphere_log(a, z)) == pytest.approx(t * np.linalg.norm(v))
    assert m.fr_action(a, b, 2.) == pytest.approx(2 * (np.arccos(a @ b)**2))
    np.testing.assert_allclose(m.sphere_log(a, a), 0., atol=1e-15)


def test_mirror_flow_tangent_matches_finite_difference():
    m = module("geometry")
    p, a = np.array([.2, .5, .3]), np.array([.5, -.3, 2.])
    v = m.sqrt_tangent(p, a)
    assert v @ np.sqrt(p) == pytest.approx(0., abs=1e-15)
    q = m.mirror_step(p, a, 4.)
    assert q.min() > 0 and q.sum() == pytest.approx(1.)
    fd = (np.sqrt(m.mirror_step(p, a, 1e-6)) - np.sqrt(m.mirror_step(p, a, -1e-6))) / 2e-6
    np.testing.assert_allclose(v, fd, atol=1e-7, rtol=0)


def test_graph_action_kkt_and_no_net_reaction():
    m = module("geometry")
    p, z = np.array([.2, .3, .5]), np.array([.2, -.3, .1])
    d = np.array([[1., 0.], [-1., 1.], [0., -1.]])
    w = np.array([.25, .4])
    value, f, r, u = m.graph_action(p, z, d, w)
    np.testing.assert_allclose(d @ f + r, z, atol=1e-13)
    np.testing.assert_allclose(f / w, d.T @ u, atol=1e-13)
    assert r.sum() == pytest.approx(0., abs=1e-14)
    assert value == pytest.approx(np.sum(f*f / w) + np.sum(r*r / p))
    assert m.graph_action(p, z, d[:, :0], w[:0])[0] == pytest.approx(np.sum(z*z / p))


def test_split_rank_has_finite_sample_group_coverage_and_vacuity():
    m = module("conformal")
    for n in (3, 8, 9, 12, 24):
        data = np.arange(n+1)
        successes = sum(x <= m.split_quantile(data[data != x], .1) for x in data)
        assert successes / len(data) >= .9
    assert np.isinf(m.split_quantile(np.arange(8), .1))
    assert m.split_quantile(np.arange(9), .1) == 8
    assert m.split_quantile([2, 2, 2], .5) == 2


def test_weighted_rank_includes_oracle_test_atom():
    m = module("conformal")
    weights = np.array([1., 2., 4., 1., 3., 1.])
    scores = np.array([0., 4., 2., 3., 7., 6.])
    ok = []
    for j in range(len(scores)):
        ix = np.arange(len(scores)) != j
        ok.append(scores[j] <= m.weighted_quantile(scores[ix], weights[ix], weights[j], .25))
    assert np.dot(weights, ok) / weights.sum() >= .75
    assert np.isinf(m.weighted_quantile([1., 2.], [1., 1.], 10., .2))


def test_paired_max_calibration_uses_people_not_pairs():
    m = module("conformal")
    np.testing.assert_array_equal(m.group_max([.2, .7, .5, .8, .1], [0, 1, 0, 1, 1]), [.5, .8])
    r = m.mondrian_radii(np.arange(11.), [0] * 9 + [1] * 2, [0, 1, 2], .1)
    np.testing.assert_array_equal(r, [8., np.inf, np.inf])


def test_proxy_and_adaptive_oracle_vacuity_and_caps():
    m = module("conformal")
    assert m.proxy_lower(np.full(9, 9.), np.arange(1., 10.), [8.], 20., .1)[0] == 0.
    assert m.adaptive_oracle([6]*10, [5]*10, [4]*10, [6]*9+[2], [.8]*10,
                             [6, 7], [5, 1], [.8, .8], .1).tolist() == [4., 0.]


@pytest.mark.parametrize("right_nuisance", ["event", "censor"])
def test_competing_right_censor_augmentation_doubly_robust_identity(right_nuisance):
    m = module("conformal")
    x, w = np.polynomial.legendre.leggauss(32)
    points = np.r_[np.tile((x + 1.)/2., 3), 1.]
    causes = np.r_[np.repeat([1, 2, 0], len(x)), 0]
    true_r, true_g = np.array([.45, .2]), .3
    density = np.repeat([*true_r, true_g], len(x)) * np.exp(-(true_r.sum()+true_g)*points[:-1])
    mass = np.r_[np.tile(w/2., 3)*density, np.exp(-(true_r.sum()+true_g))]
    r = true_r if right_nuisance == "event" else np.array([.1, .7])
    c = true_g if right_nuisance == "censor" else .63
    scores = m.augmented_failure(np.broadcast_to(r, (len(points), 1, 2)),
                                 np.full((len(points), 1), c), [0., 1.], points, causes,
                                 np.ones_like(points), 1)
    assert mass @ scores == pytest.approx(true_r[0] / true_r.sum() * (-np.expm1(-true_r.sum())), abs=1e-12)


def test_ggn_rank_deficiency_spectral_support_and_witness():
    m = module("rashomon")
    b = np.array([[1., 2., 0., -1.], [1., 2., 0., -1.], [0., 1., 2., 0.]])
    a = np.array([[.4, 2., 3., 1.], [1., -.5, 0., -.2]])
    gg = m.GGN(b, .03)
    dense = b.T @ b + .03 * np.eye(4)
    np.testing.assert_allclose(gg.solve(a), np.linalg.solve(dense, a.T).T, atol=1e-11)
    support, witness = gg.support(a[0], .2)
    assert witness @ dense @ witness / 2 == pytest.approx(.2)
    assert a[0] @ witness == pytest.approx(support)
    q = gg.image(a)
    np.testing.assert_allclose(q, a @ np.linalg.solve(dense, a.T), atol=1e-11)
    vals, vecs = np.linalg.eigh(q)
    assert gg.support(vecs[:, -1] @ a, .2)[0] == pytest.approx(np.sqrt(.4*vals[-1]))
    rot, _ = np.linalg.qr(np.random.default_rng(4).normal(size=(4, 4)))
    assert m.GGN(b @ rot, .03).support(a[0] @ rot, .2)[0] == pytest.approx(support)


def test_gram_ledoit_wolf_matches_dense_reference():
    from sklearn.covariance import ledoit_wolf_shrinkage

    m = module("rashomon")
    x = np.random.default_rng(11).normal(size=(13, 20)) * np.linspace(.1, 2., 20)
    x -= x.mean(axis=0)
    got, _ = m.shrinkage(x @ x.T, x.shape[1])
    assert got == pytest.approx(ledoit_wolf_shrinkage(x, assume_centered=True), abs=1e-13)


def test_expected_fisher_is_not_observed_label_score():
    m = module("rashomon")
    j = np.array([[1., 2.], [1., -1.]])
    b = m.bernoulli_rows(j, [.2, .7])
    np.testing.assert_allclose(b.T @ b, j.T @ np.diag([.08, .105]) @ j)
    assert not np.allclose(b.T @ b, j.T @ np.diag([.02, .045]) @ j)


def test_star_sampling_is_stable_for_any_order_and_never_splits_a_person():
    m = module("star")
    ids = ["alpha", "beta", "gamma", "gamma", "alpha", "delta"]
    a = m.select_people(ids, 2, 1729)
    b = m.select_people(reversed(ids), 2, 1729)
    assert a == b and len(a) == 2 and a <= set(ids)
    with pytest.raises(ValueError):
        m.select_people(ids, 4001, 1729)


def test_diagnostic_folds_refuse_unknown_or_class_degenerate_recipient_maps():
    m = module("diagnostic_pilot")
    labels = np.tile([0, 1], 20)
    groups = np.repeat(np.arange(20), 2)
    folds = tuple(m.group_folds(labels, groups, 5, 1729))
    assert len(folds) == 5
    np.testing.assert_array_equal(np.sort(np.concatenate([b for _, b in folds])), np.arange(40))
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te])
    for bad in (None, np.repeat("none", 40)):
        with pytest.raises(ValueError):
            tuple(m.group_folds(labels, bad, 5, 1729))


def test_heldout_omic_outlier_does_not_change_fitted_transforms_or_gram():
    m = module("diagnostic_pilot")
    raw = np.array([[1, 2, 1], [1, 4, 1], [3, 1, 2], [2, 2, 0], [5, 3, 1]], float)
    train = raw[:4]
    k = m.KernelFit(train, "clr_rbf", .5)
    original = k.training.copy()
    k.embed(np.array([[1e7, 0, 0], [3., 5., 2.]]))
    np.testing.assert_array_equal(original, k.training)
    np.testing.assert_allclose(k.embed(train), original, atol=1e-12)
    assert np.isfinite(k.embed(raw[4:])).all()


def test_trajectory_pairs_never_use_target_or_other_people_as_history():
    m = module("composition_pilot")
    g, t = np.array(["A", "B", "A", "B", "A"]), np.array([0, 1, 1, 2, 3])
    edges = m.PairIndex.build(g, t)
    np.testing.assert_array_equal(edges.left, [0, 0, 2, 1])
    np.testing.assert_array_equal(edges.right, [2, 4, 4, 3])
    np.testing.assert_array_equal(edges.prev, [-1, -1, 0, -1])
    p = np.array([[.5,.5],[.6,.4],[.55,.45],[.4,.6],[.3,.7]])
    a = m.predict_pairs(p, edges, [2], np.array([.4,.6]), ("huber", 2.), 1e-4)
    changed = p.copy()
    changed[[1, 3, 4]] = [[0, 1], [1, 0], [1, 0]]
    np.testing.assert_array_equal(a, m.predict_pairs(changed, edges, [2], np.array([.4,.6]), ("huber", 2.), 1e-4))
    np.testing.assert_allclose(a.sum(axis=1), 1.)


def test_inverse_risk_and_censor_support_use_exact_within_bin_times():
    m = module("clinical_pilot")
    rates = np.array([[[.1,.1], [.1,.1]], [[0.,0.],[0.,0.]]])
    k = np.array([0., 1., 5.])
    got = m.risk_time(rates, k, .2)
    np.testing.assert_allclose(got, [-np.log(.6)/.2, 5.])
    np.testing.assert_allclose(m.censor_cap(np.array([[.2,.2], [0.,0.]]), k, .5), [-np.log(.5)/.2, 5.])


def test_yeo_johnson_truncated_cdf_and_inverse_are_consistent():
    m = module("clinical_pilot")
    for power in [0., .5, 1., 2.]:
        y = np.array([0., .6, 1.8, 9.])
        center, scale = np.array([1., 0., .2, 1.]), np.full(4, 2.)
        p = m.transformed_cdf(y, center, scale, power)
        np.testing.assert_allclose(m.transformed_ppf(p, center, scale, power), y, atol=2e-6)
        np.testing.assert_array_equal(m.transformed_ppf([0., 1.], center[:2], scale[:2], power), [0., np.inf])


def test_release_refuses_person_rows_nonfinite_numbers_and_unknown_fields(tmp_path):
    m = module("artifacts")
    p = m.report("cpu_pilot", 1729, {"python": "3.11.3"}, "a" * 64)
    p["cohorts"]["UAE"] = m.measured("b" * 64, {"eligible_people": 4, "risk_auc_supported": .75})
    file = tmp_path / "result.json"
    m.write_report(file, p)
    assert m.read_report(file) == p
    for bad in ({"participant_id": 3}, {"observations": [{"creatinine": 2.}]}, {"risk_auc_supported": np.nan},
                {"p12356": .4}, {"prediction": "2.67"}):
        from copy import deepcopy
        invalid = deepcopy(p)
        invalid["cohorts"]["UAE"]["metrics"].update(bad)
        with pytest.raises(ValueError):
            m.write_report(file, invalid)
    assert m.read_report(file) == p


def test_smoke_static_rejects_neighbor_torch_import(tmp_path):
    m = module("smoke")
    py = tmp_path / "contracts.py"
    py.write_text("import torch as renamed_torch\n")
    with pytest.raises(ValueError, match="Torch"):
        m.validate_ast(py)
    py.write_text("import numpy as np\nx = np.array([1])\n")
    m.validate_ast(py)


def test_uae_zero_time_censoring_is_audited_not_treated_as_an_event():
    m = module("sources")
    np.testing.assert_array_equal(m.uae_eligible([0., 4., 1.], [0, 1, 0]), [False, True, True])
    for time, event in (([0.], [1]), ([-1.], [0]), ([2.], [1.5])):
        with pytest.raises(ValueError):
            m.uae_eligible(time, event)


@pytest.mark.parametrize("filename", ["GSM42_20_FPKM.txt.gz", "GSM42_21A_S8_FPKM.txt.gz"])
def test_biopsy_archive_keys_on_gsm_not_sequencer_suffix(filename):
    m = module("sources")
    assert m.fpkm_accession(filename) == "GSM42"
    with pytest.raises(ValueError):
        m.fpkm_accession("../" + filename)


def test_smoke_executes_full_static_inventory_and_legacy_certificate():
    s = module("smoke")
    root = Path(__file__).resolve().parents[1]
    out = s.run_smoke(root, False, "cpu")
    assert out["legacy_verified"] == 68 and out["cpu"] == "pass"
    if importlib.util.find_spec("torch") is None:
        assert out["torch"] == "not installed: AST only"
        with pytest.raises(RuntimeError, match="Torch not installed"):
            s.run_smoke(root, True, "cpu")
    else:
        assert out["torch"] == "pass" and out["max_abs_delta"] <= 1e-6


def test_publisher_is_idempotent_does_not_promote_cpu_to_cuda_and_keeps_missing_width():
    a, p = module("artifacts"), module("publish")
    r = a.report("cpu_pilot", 1729, {"python": "3.11.3"}, "a"*64)
    r["cohorts"]["STAR"] = a.measured("b"*64, {"audit": {"eligible_people": 8}, "creatinine": {"day730": {
        "observations": 2, "methods": {"dcp_mondrian": {"coverage": 1., "finite": 0, "mean_width": None}}
    }}})
    source = "# V5\n\n## Abstract\n\nProofs.\n\n## Results\n\n<!-- V5_METRICS_BEGIN -->\n<!-- V5_METRICS_END -->\n"
    output = p.markdown(source, r, None)
    assert "[A100 EXECUTION PENDING]" in output and "unbounded" in output
    assert p.markdown(output, r, None) == output
    tex = p.latex(output)
    assert "\\begin{abstract}" in tex and "\\end{document}" in tex and "unbounded" in tex
    with pytest.raises(ValueError, match="track"):
        p.markdown(source, r, r)


def test_cpu_consolidation_preserves_each_report_provenance_without_duplicate_cohorts():
    a, p = module("artifacts"), module("publish")
    first = a.report("cpu_pilot", 1729, {"python": "3.11.3"}, "a"*64)
    second = a.report("cpu_pilot", 1729, {"python": "3.11.3"}, "b"*64)
    first["cohorts"]["UAE"] = a.measured("e"*64, {"eligible_people": 7})
    second["cohorts"]["STAR"] = a.measured("f"*64, {"eligible_people": 8})
    combined = p.consolidate([first, second])
    assert combined["cohort_code_sha256"] == {"STAR": "b"*64, "UAE": "a"*64}
    assert a.validate(combined) == combined
    with pytest.raises(ValueError, match="duplicate"):
        p.consolidate([first, first])
