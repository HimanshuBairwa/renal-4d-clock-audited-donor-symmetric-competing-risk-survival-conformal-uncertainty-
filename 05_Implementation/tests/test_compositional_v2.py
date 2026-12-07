"""Mathematical fixtures (no clinical outcomes); protect the v2 estimands."""
import numpy as np
import riemannian_ou as fr


def fixture():
    rng = np.random.default_rng(19)
    return (rng.dirichlet([.3, .7, 1.2], size=15), np.repeat(np.arange(5), 3),
            np.tile([0., 1., 15.], 5))


def test_arithmetic_prediction_uses_actual_euclidean_anchor():
    from compositional_v2 import anchors, predict_matched
    train = np.array([[1., 0.], [.25, .75], [.25, .75]])
    origin = np.array([.2, .8])
    eu, sph = anchors(train)
    np.testing.assert_allclose(eu, train.mean(axis=0))
    assert not np.allclose(eu, sph)
    pred = predict_matched(origin, eu, sph, 1., np.log(2))
    np.testing.assert_allclose(pred['Arith_Euclidean'], (origin + train.mean(0)) / 2)
    np.testing.assert_allclose(pred['Arith_SphAnchor'], (origin + sph) / 2)
    np.testing.assert_allclose(pred['FR_OU_dual_regime'], fr.geodesic(origin, sph, .5))


def test_inner_lopo_scores_match_explicit_double_exclusion_in_each_regime():
    from compositional_v2 import fold_selection, RATES
    p, who, t = fixture()
    edge, _ = fr.edges(who, t)
    choice, curves = fold_selection(np.sqrt(p), who, t, edge, 3, {})
    for name, condition in [('short', lambda d: d <= 3), ('long', lambda d: d > 3), ('pooled', lambda d: True)]:
        per_person = []
        for inner in [0, 1, 2, 4]:
            losses = []
            for i, j in edge[who[edge[:, 0]] == inner]:
                dt = t[j] - t[i]
                if not condition(dt):
                    continue
                other = (who != inner) & (who != 3) & (t == t[j])
                u = np.sqrt(p[other]).sum(0)
                a = (u / np.linalg.norm(u))**2
                losses.append([fr.distances(fr.relax(p[i], a, dt, th), p[j])[1]**2 for th in RATES])
            per_person.append(np.mean(losses, axis=0))
        expected = np.mean(per_person, axis=0)
        np.testing.assert_allclose(curves[name], expected, atol=2e-14)
        assert choice[name] == RATES[np.argmin(expected)]
    # A large perturbation to EVERY outer-person measurement cannot change any training curve.
    p[who == 3] = [1., 0., 0.]
    after, other = fold_selection(np.sqrt(p), who, t, edge, 3, {})
    assert choice == after
    for name in curves:
        np.testing.assert_array_equal(curves[name], other[name])


def test_disjoint_regime_without_training_support_uses_pooled_not_test_data():
    from compositional_v2 import fold_selection
    p, who, t = fixture()
    t *= 10
    ed, _ = fr.edges(who, t)
    selected, scores = fold_selection(np.sqrt(p), who, t, ed, 2, {})
    assert scores['short'] is None and selected['short'] == selected['pooled']


def test_memory_selector_cannot_see_future_origins():
    from compositional_v2 import history_sources
    p, who, t = fixture()
    old = history_sources(p, who, t)
    p[t == 15] = [0, 1, 0]
    new = history_sources(p, who, t)
    for k in ['CLR_EW7', 'CLR_EW1_5']:
        np.testing.assert_array_equal(old[k][t < 15], new[k][t < 15])
