"""Synthetic fold-worker parity; no registry exports or private caches."""
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_array_equal
import pytest


IMPL = Path(__file__).resolve().parent
sys.path.insert(0, str(IMPL))
_SCORE_FIELDS = ('fold', 'group', 'time', 'cause', 'recipient', 'donor_status', 'stratum', 'pair', 'lab', 'binary')


def _case(arm):
    from v7_sota.registry import renal_config
    from v7_sota.registry_inputs import FAMILY_RESIDUALS, HISTORY_WIDTH
    from v7_sota.release import configurations
    from v8_renal.ablation import arm_families

    legacy, cfg = configurations()
    legacy.update(folds=5, bootstraps=9)
    cfg['renal_4d'].update(torch_budget_cpu=2, microbatch_cpu=9, bootstrap_draws=9)
    if arm is not None:
        cfg = renal_config(cfg, arm, 'cpu')
    cfg['torch'].update(hidden=8, cpu_batch=24, distance_block=16, inner_steps=2, pilot_steps=2, microbatch=9)
    cfg['registry'].update(horizons=[365], shapley_reference_rows=13, inner_repeats=1, diagnostic_episode_limit=0)
    if arm is None:
        cfg['registry'].update(inner_variants=['full'], selection_variants=['full'])
    cfg['survival']['score_block'] = 7
    rng = np.random.default_rng(412)
    studies = {}
    n = 100
    i = np.arange(n)
    folds = (i // 2) % legacy['folds']
    for t, name in enumerate(arm_families(arm) if arm is not None else FAMILY_RESIDUALS):
        x = rng.normal(size=(n, 8)).astype('f4')
        donor = np.column_stack((45 + 6*x[:, 0], 26 + x[:, 1], 1.3 + .2*x[:, 2], i%2, i%3==0, i%7==0, i%5==0)).astype('f4')
        recipient = np.column_stack((55 + 7*x[:, 1], i%2, 27 + x[:, 2], 1.8 + .1*x[:, 3], 2 + .1*x[:, 4],
                                     2013 + i%14, i%5, i%2)).astype('f4')
        compat = np.column_stack((12 + x[:, 4], 20 + x[:, 5], i%3==0, i%4==0, 1 + .1*x[:, 6],
                                  i%11==0, i%12==0, 10 + x[:, 7], i%7==0, i%6==0)).astype('f4')
        compat[i%9==0, 2] = np.nan
        lab = np.column_stack((1.4 + .3*x[:, 0] + .1*(i%3), 1.8 + .2*x[:, 2] + .1*(i%2))).astype('f4')
        lab[i%13==0, 0] = np.nan
        binary = (i%2)[:, None]
        time = np.select([i%6==0, i%6==1, i%6==4], [30., 160., 220.], default=450.)
        cause = np.select([i%6==0, i%6==1, i%23==0], [1, 2, -1], default=0)
        if name == 'liver':
            cause = np.where(cause == 2, 1, cause)
        if name == 'recovery':
            time[:] = np.nan
            cause[:] = -1
            lab[:] = np.nan
            binary = np.column_stack((i%2, np.where(i%2, (i//2)%2, -1)))
        residual = {f'residual_{k}': rng.uniform(.1, 2., (n, len(FAMILY_RESIDUALS[name].get(k, {})))).astype('f4')
                    for k in ('donor', 'recipient', 'compat')}
        paired = i < 40 if name == 'kidney' else np.zeros(n, bool)
        mass = 70 + x[:, 1]
        donor[i[paired][1::2]] = donor[i[paired][::2]]
        mass[i[paired][1::2]] = mass[i[paired][::2]]
        residual['residual_donor'][i[paired][1::2]] = residual['residual_donor'][i[paired][::2]]
        counts = (i*7 + t)%4
        offsets = np.r_[0, counts.cumsum()]
        history = rng.normal(size=(offsets[-1], HISTORY_WIDTH)).astype('f4')
        history[::4, 0] = np.nan
        lane = {'seq_offsets': offsets, 'seq_days': -np.concatenate([np.arange(k, 0, -1) for k in counts]).astype('f4'),
                'seq_values': history}
        studies[name] = {'fold': folds.copy(), 'group': t*n + np.where(paired, i//2, i), 'time': time, 'cause': cause,
                         'donor': donor, 'recipient': recipient, 'compat': compat, 'lab': lab, 'binary': binary,
                         'pair': np.where(paired, i//2, -1), 'stratum': i%3, 'donor_status': np.full(n, int(name=='living')),
                         'donor_mass_kg': mass, 'x': x, **residual,
                         'history_lanes': {'strict': lane, 'recorded': lane}}
    return studies, legacy, cfg


def _portable(value):
    if type(value) is dict:
        for key, child in value.items():
            _portable(key)
            _portable(child)
    elif type(value) is tuple:
        for child in value:
            _portable(child)
    elif isinstance(value, np.ndarray):
        assert not value.dtype.hasobject
    else:
        assert type(value) in (int, bool, float, str, type(None)), type(value)


def _exact(a, b):
    if isinstance(a, Mapping):
        assert a.keys() == b.keys()
        for k in a:
            _exact(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        for x, y in zip(a, b, strict=True):
            _exact(x, y)
    elif is_dataclass(a):
        assert type(a) is type(b)
        for f in fields(a):
            _exact(getattr(a, f.name), getattr(b, f.name))
    else:
        assert_array_equal(a, b)


@pytest.mark.parametrize('arm', ['ABL_RENAL_ONLY', 'ABL_BALANCED', None])
def test_saved_fold_matches_eager_shard_exactly(arm, tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    from v7_sota import registry as reg
    from v8_renal.lanes import RENAL_TRAIN

    studies, legacy, cfg = _case(arm)
    eager_work, saved_work = tmp_path/'eager', tmp_path/'saved'
    eager_work.mkdir()
    saved_work.mkdir()
    args = ({'scope': 'synthetic'}, {'source': 'synthetic'}, 'cpu', False, (31, 37), 0)
    eager = reg.fit_fold(studies, legacy, cfg, eager_work, *args, arm=arm)
    live_predict = reg.predict

    def proper_only(model, inputs, name, rows, *a, **kw):
        assert np.all(studies[name]['fold'][rows] >= 2), 'fit predicted on outer calibration or test'
        return live_predict(model, inputs, name, rows, *a, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(reg, 'predict', proper_only)
        saved = reg.fit_fold(studies, legacy, cfg, saved_work, *args, arm=arm, defer_score=True)
    expected = reg.score_fold(studies, legacy, cfg, eager, arm=arm)
    _portable(saved)
    assert 'joined' not in saved and 'pred' not in saved
    directory = saved_work/'checkpoints-v7'
    assert {p.name for p in directory.iterdir()} == {'joint-0-31.pt', 'joint-0-37.pt'}
    score_studies = {n: {k: studies[n][k] for k in _SCORE_FIELDS} for n in (RENAL_TRAIN if arm else studies)}

    def forbid(*a, **kw):
        pytest.fail('scoring attempted to refit')

    real_load = torch.load
    loads = []

    def load(path, *a, **kw):
        assert kw['weights_only'] is True
        loads.append(Path(path).name)
        return real_load(path, *a, **kw)

    with monkeypatch.context() as patch:
        for name in ('fit_joint', '_fit_variation', '_risk_fold', '_class_models', '_lab_reference', 'RateFit'):
            patch.setattr(reg, name, forbid)
        patch.setattr(torch, 'load', load)
        got = reg.score_saved_fold(score_studies, legacy, cfg, saved, directory, arm=arm)
    assert loads == ['joint-0-31.pt', 'joint-0-37.pt']
    _exact(expected, got)
    assert got['matched_risk']['kidney'][365][0].shape[1] == 4
    assert got['matched_binary']['recovery'][1]
    assert got['bands']['kidney'][365]
    assert 'v6_cqr' in got['lab']['kidney']['ensemble', 'lab1'][0]
    assert got['stats']['kidney']['donor_log_rate_gap'] == [0., 0.]
    merge_studies = {n: {k: s[k] for k in ('group', 'binary', 'lab', 'pair')} for n, s in score_studies.items()}
    eager_paired, saved_paired = {}, {}
    _exact(reg.merge_fold_scores(merge_studies, legacy, cfg, [expected], arm=arm, paired=eager_paired),
           reg.merge_fold_scores(merge_studies, legacy, cfg, [got], arm=arm, paired=saved_paired))
    _exact(eager_paired, saved_paired)

    # Same folds and even the same donor component, but the outcomes of two mates are swapped.
    reordered = {**score_studies, 'kidney': {**score_studies['kidney']}}
    time = reordered['kidney']['time'].copy()
    time[[0, 1]] = time[[1, 0]]
    reordered['kidney']['time'] = time
    with pytest.raises(ValueError, match='alignment'):
        reg.score_saved_fold(reordered, legacy, cfg, saved, directory, arm=arm)


def test_tabm_checkpoint_replays_proper_ple_and_ragged_history(tmp_path):
    pytest.importorskip('torch')
    from v6_pan_optn.contracts import fold_split
    from v7_sota.registry import _trial_config
    from v7_sota.training import (PreparedScoringInput, fit_joint, joint_model_spec, load_scoring_model,
                                  predict, prepare_scoring_input)

    studies, legacy, cfg = _case('ABL_RENAL_ONLY')
    cfg = _trial_config(cfg, 'sota_tabm')
    cfg['torch']['logical_steps'] = 2
    by = {k: fold_split(s['fold'], 0, legacy['folds']) for k, s in studies.items()}
    path = tmp_path/'joint-0-31.pt'
    net, inputs, receipt = fit_joint(studies, {k: roles[0] for k, roles in by.items()}, cfg, 'cpu', False,
                                     31, 1, path, 'synthetic', True)
    _, cal, test = by['kidney']
    ix = np.r_[cal, test]
    spec = joint_model_spec(inputs, cfg, 'cpu')
    prepared = prepare_scoring_input(inputs, 'kidney', ix, 9)
    assert len(prepared['history']) > 0
    assert prepared['history'].ndim == 2
    replay = PreparedScoringInput('kidney', prepared, inputs.knots)
    actual = load_scoring_model(path, spec, 'cpu', 'synthetic', receipt['epochs'])
    expected = predict(net, inputs, 'kidney', ix, 9, False)
    got = predict(actual, replay, 'kidney', np.arange(len(ix)), 9, False)
    assert got['member_eta'].shape[1] == 4
    _exact(expected, got)
    with pytest.raises(ValueError, match='matching final checkpoint'):
        load_scoring_model(path, spec, 'cpu', 'wrong provenance', receipt['epochs'])


def test_renal_merge_counts_cross_fold_score_ties_with_ipcw():
    pytest.importorskip('torch')
    from v7_sota.registry import _merged_fold_metrics

    # A 2-weight positive ties a 3-weight negative and loses to a 1-weight negative.
    # A 1-weight positive beats both. Unknown rows have zero weight.
    a = np.array([[1., .3, 2.], [0., .6, 1.], [-1., .9, 0.]])
    b = np.array([[0., .3, 3.], [1., .9, 1.]])
    got = _merged_fold_metrics([a, b], renal=True)
    assert got['auc'] == 7/12
    assert got['unknown'] == 1 and got['n'] == 5
    assert got['ipcw_brier'] == pytest.approx((2*.7**2 + .6**2 + 3*.3**2 + .1**2)/5)


def test_shapley_covariance_is_additive_without_normalization():
    pytest.importorskip('torch')
    from v7_sota.registry import _shapley_blocks, attribution_moments

    x = np.array([[.11, -.013, .027, .7], [.32, .1, -.2, .7], [-.19, .21, .15, .7], [.5, .2, .2, .7]])
    ref = np.array([.03, .07, -.08, 0.])
    pred = x.sum(1)
    phi, base = _shapley_blocks(x, ref, lambda v: v, pred)
    np.testing.assert_allclose(phi, x[:, :3] - ref[:3], rtol=0, atol=2*np.finfo(float).eps)
    count, _, variance, cov, _ = attribution_moments(phi, phi.sum(1) + base)
    assert count == 4
    assert abs(cov.sum() - variance) <= 5.56e-17
