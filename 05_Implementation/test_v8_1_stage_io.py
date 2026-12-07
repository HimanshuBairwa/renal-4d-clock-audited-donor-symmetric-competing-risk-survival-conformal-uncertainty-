"""Disk-backed stage handoffs on synthetic arrays; never opens registry inputs."""
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_array_equal
import pytest

IMPL = Path(__file__).resolve().parent
sys.path.insert(0, str(IMPL))
sys.path.insert(0, str(IMPL.parent / '06_Experiments' / 'Unified' / 'v7_a100'))


def test_shards_open_only_requested_fields_and_detect_tampering(tmp_path, monkeypatch):
    from v7_sota.registry_shards import read_study_shard, write_study_shard
    from v8_renal.worker_contract import sha_file

    tickets = np.arange(15, dtype=np.int32).reshape(5, 3).T
    renal = write_study_shard(tmp_path, 'strict', 'kidney', {'group': tickets, 'x': tickets + 1})
    write_study_shard(tmp_path, 'strict', 'liver', {'group': tickets + 2})
    opened = []
    load = np.load

    def watched(path, **kw):
        opened.append(Path(path))
        assert kw == {'mmap_mode': 'r', 'allow_pickle': False}
        return load(path, **kw)

    monkeypatch.setattr(np, 'load', watched)
    groups = read_study_shard(tmp_path, 'strict', 'kidney', digest=sha_file(renal), fields={'group'})
    assert set(groups) == {'group'}
    assert_array_equal(groups['group'], tickets)
    assert groups['group'].flags.c_contiguous and not groups['group'].flags.writeable
    assert len(opened) == 1 and opened[0].parent == renal.parent
    path = opened[0]
    groups['group']._mmap.close()
    with path.open('ab') as stream:
        stream.write(b'tampered')
    with pytest.raises(ValueError, match='digest'):
        read_study_shard(tmp_path, 'strict', 'kidney', fields={'group'})
    with pytest.raises(ValueError, match='shard'):
        write_study_shard(tmp_path, '../outside', 'kidney', {})


def test_stage_plan_uses_distinct_fit_score_processes_and_independent_merge():
    from run_v8_workers import jobs_for

    arm = 'ABL_RENAL_ONLY'
    assert jobs_for(('audit', 'fit', 'score', 'renal-eval'), arm) == [
        ('audit', arm, None),
        *(('fit', arm, f) for f in range(5)),
        *(('score', arm, f) for f in range(5)),
        ('score', arm, None), ('renal-eval', arm, None),
    ]
    assert jobs_for(('fit', 'score'), arm, fold=3) == [('fit', arm, 3), ('score', arm, 3)]
    with pytest.raises(ValueError, match='fold'):
        jobs_for(('audit',), arm, fold=3)


def test_stage_resume_rejects_unsafe_declared_outputs(tmp_path):
    from v8_renal.worker_contract import StageReceipt, receipt_path, resume_checked, sha_file

    run = tmp_path/'run'
    run.mkdir()
    outside = tmp_path/'unrelated'
    outside.write_bytes(b'fixture')
    arm = 'ABL_RENAL_ONLY'
    stage = StageReceipt(str(run), 'fit', arm, 1, {}, {'../unrelated': sha_file(outside)}, 'b',
                         'completed', 0, 100, .25)
    stage.write(receipt_path(run, 'fit', arm, 1))
    with pytest.raises(ValueError, match='traversal|outside|registered|relative'):
        resume_checked(run, 'fit', arm, 1, inputs={}, bundle='b')


def test_sorted_grouped_runs_preserve_cross_fold_ties():
    from v8_renal.paired import sorted_auc_runs, merge_auc_runs

    # Positive weights [2 at .5, 1 at .8]; negative weights [3 at .5, 1 at .7].
    # Concordance: 2 * 3 / 2 + 1 * 4 = 7; total cross-class pair weight: 3 * 4.
    first = sorted_auc_runs(np.array([1, 0, -1]), np.array([.5, .7, .9]), np.array([2., 1., 0.]))
    second = sorted_auc_runs(np.array([0, 1]), np.array([.5, .8]), np.array([3., 1.]))
    assert merge_auc_runs([first, second]) == 7. / 12.
    assert merge_auc_runs([sorted_auc_runs(np.array([0]), np.array([.5]), np.array([1.]))]) is None


def test_incident_control_uses_only_clocked_linkage_and_both_heldout_arms():
    from v7_sota.causal import _incident_control_fold

    # Both recorded arms exist among the complete cohort, but not all were observed incident,
    # clocked and linked to the prespecified immutable outcome.
    arm = np.tile([0, 1], 16)
    p, test = np.arange(16), np.arange(16, 32)
    data = {'x': np.zeros((32, 2)), 'arm': arm, 'baseline_control': 20. + 4.*arm,
            'incident_control_eligible': np.ones(32, bool)}
    ix, scores = _incident_control_fold(data, p, test, lo=.05, hi=.95)
    assert_array_equal(ix, test)
    assert_array_equal(scores, np.full(16, 4.))
    for role in (p, test):
        isolated = data['incident_control_eligible'].copy()
        isolated[role[arm[role] == 1]] = False
        assert _incident_control_fold(dict(data, incident_control_eligible=isolated), p, test, lo=.05, hi=.95) is None
    absent = {k: v for k, v in data.items() if k != 'incident_control_eligible'}
    assert _incident_control_fold(absent, p, test, lo=.05, hi=.95) is None


def test_poisson_tree_target_and_weight_drop_only_unexposed_cells():
    from v7_sota.poisson_screen import exposure_target

    exposed, target, weight = exposure_target(np.array([4., 0., 2.]), np.log([.5, .5, 2.]),
                                               np.array([1., 0., 0.]))
    assert_array_equal(exposed, [True, False, True])
    assert_array_equal(target, [.5, 0.])
    assert_array_equal(weight, [2., 4.])
    assert target @ weight == 1.
    with pytest.raises(ValueError, match='event has no exposure'):
        exposure_target(np.array([0.]), np.array([0.]), np.array([1.]))


def test_poisson_tree_offsets_drop_unobserved_and_unexposed_columns():
    from v7_sota.poisson_screen import fit_tree_offsets

    rng = np.random.default_rng(7)
    n_fit, n_eval, bins = 60, 12, 3
    knots = np.array([0., 180., 365., 1825.])
    x_fit = rng.normal(size=(n_fit, 4))
    x_fit[:, 1] = np.nan
    x_fit[:, 2] = np.nan
    time = rng.uniform(30., 900., size=n_fit)
    cause = np.tile([0, 1, 2], n_fit // 3)
    # Column 2 has finite values only on rows with zero exposure.
    time[0], cause[0] = 0., 0
    x_fit[0, 2] = 3.5
    x_eval = rng.normal(size=(n_eval, 4))
    x_eval[:, 1] = np.nan
    x_eval[:, 2] = np.nan
    fit_blocks = np.zeros((n_fit, 4, bins, 2))
    eval_blocks = np.zeros((n_eval, 4, bins, 2))
    out = fit_tree_offsets(x_fit, fit_blocks, time, cause, x_eval, eval_blocks, knots, seed=11)
    assert out is not None and out.shape == (n_eval, bins, 2) and np.isfinite(out).all()


def test_registered_covariance_limit_rejects_sub_picounit_residual():
    pytest.importorskip('torch')
    from v7_sota.registry import attribution_moments

    risk = np.array([0., .25, .5, .75])
    exact = np.column_stack((risk, np.zeros((4, 2))))
    moments = attribution_moments(exact, risk, max_abs_error=5.56e-17)
    assert moments[3].sum() - moments[2] == 0.
    wrong = exact.copy()
    wrong[3, 0] += 1e-12
    with pytest.raises(AssertionError, match='covariance'):
        attribution_moments(wrong, risk, max_abs_error=5.56e-17)


def test_worker_science_round_trips_one_real_synthetic_fold(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    from types import SimpleNamespace
    import renal_worker as worker
    from test_v8_1_fold_kernels import _case, _exact
    from v7_sota import registry
    from v7_sota.registry_shards import read_study_shard, write_study_shard
    from v7_sota.release import _peak_rss_bytes
    from v8_renal.worker_contract import complete_stage, sha_file

    arm = 'ABL_RENAL_ONLY'
    studies, legacy, cfg = _case(arm)
    cfg['registry']['phase2c_poisson_diagnostic'] = True
    conf, source = {'seeds': [31], 'scope': 'synthetic'}, {'source': 'synthetic fold fixture'}
    gate = {'bundle': 'synthetic-only', 'run_dir': str(tmp_path)}
    monkeypatch.setattr(worker, '_gate', lambda run: gate)
    monkeypatch.setattr(worker, '_guard', lambda: lambda **_: _peak_rss_bytes())
    monkeypatch.setattr(worker, '_settings', lambda gate, arm: (legacy, cfg, conf))
    manifests = [write_study_shard(tmp_path, 'strict', name, study) for name, study in studies.items()]
    manifests.append(write_study_shard(tmp_path, 'strict', 'liver', {'unrequested': np.arange(2)}))
    manifests.append(worker._json(tmp_path/'audit.json', {'source': source}))
    complete_stage(tmp_path, 'audit', arm, None, inputs={'scope': 'synthetic only'},
                   outputs={p.relative_to(tmp_path).as_posix(): sha_file(p) for p in manifests},
                   bundle=gate['bundle'], wall_seconds=0., peak_bytes=_peak_rss_bytes())
    opened = []
    load = np.load

    def watch(path, **kw):
        path = Path(path)
        if path.parents[1].name == 'strict':
            opened.append(path.parent.name)
        assert path.parent.name != 'liver', 'unrequested family data were mapped'
        return load(path, **kw)

    monkeypatch.setattr(np, 'load', watch)
    worker.stage_fit(tmp_path, arm, gate, SimpleNamespace(fold=0))
    worker.stage_score(tmp_path, arm, gate, SimpleNamespace(fold=0))
    assert set(opened) == set(studies)
    fitted = read_study_shard(tmp_path, 'fit', f'{arm}-f0')
    offsets = fitted['ablations']['kidney']['development_folds'][0]['poisson_offset_diagnostic']
    assert offsets['status'] == 'measured' and offsets['promotion'] is False
    assert {(r['u'], r['alpha']) for r in offsets['grid']} == {(u, a) for u in (0., .5, 1.) for a in (0., .5, 1.)}
    scored = read_study_shard(tmp_path, 'score', f'{arm}-f0')
    eager = tmp_path/'eager'
    eager.mkdir()
    eager_fit = registry.fit_fold(studies, legacy, cfg, eager, conf, source, 'cpu', False, conf['seeds'], 0, arm=arm)
    merged_expected = registry.merge_fold_scores(studies, legacy, cfg,
        [registry.score_fold(studies, legacy, cfg, eager_fit, arm=arm)], arm=arm)
    merged_scored = registry.merge_fold_scores(studies, legacy, cfg, [scored], arm=arm)
    _exact(merged_expected, merged_scored)
    worker._json(tmp_path/'synthetic-merge-only.json', merged_scored)


def test_resume_rejects_hardlinked_checkpoint_before_training(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    from os import link
    from test_v8_1_fold_kernels import _case
    from v7_sota import registry

    arm = 'ABL_RENAL_ONLY'
    studies, legacy, cfg = _case(arm)
    work = tmp_path/'work'
    (work/'checkpoints-v7').mkdir(parents=True)
    unrelated = tmp_path/'unrelated.bin'
    unrelated.write_bytes(b'synthetic sentinel')
    link(unrelated, work/'checkpoints-v7/joint-0-31.pt')

    def forbidden(*a, **k):
        pytest.fail('invalid checkpoint was not rejected before training')

    monkeypatch.setattr(registry, '_fit_variation', forbidden)
    with pytest.raises(ValueError, match='linked checkpoint'):
        registry.fit_fold(studies, legacy, cfg, work, {}, {}, 'cpu', False, (31,), 0, arm=arm)


def test_audit_child_arguments_resolve_at_caller_not_worker_cwd(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from run_v8_workers import _child_args

    monkeypatch.chdir(tmp_path)
    a = SimpleNamespace(star_archives=[Path(f'part{i}.zip') for i in range(4)],
                        audit_zip=Path('audit.zip'), v6_cache=Path('star'), clock_sensitivity=False)
    args = _child_args(a, 'audit')
    paths = [Path(v) for v in args if not v.startswith('--')]
    assert paths == [tmp_path/name for name in ('part0.zip', 'part1.zip', 'part2.zip', 'part3.zip', 'audit.zip', 'star')]


def test_uncommitted_audit_requires_fresh_tag_before_input_path_access(tmp_path):
    from types import SimpleNamespace
    from renal_worker import stage_audit

    (tmp_path/'shards').mkdir()
    with pytest.raises(ValueError, match='fresh timestamped run'):
        stage_audit(tmp_path, 'ABL_RENAL_ONLY', {}, SimpleNamespace())
