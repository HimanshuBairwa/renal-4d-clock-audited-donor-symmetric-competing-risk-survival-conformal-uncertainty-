"""One guarded action per STAR worker process. Only audit may open archives."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
IMPL = REPO/'05_Implementation'
if str(IMPL) not in sys.path:
    sys.path.insert(0, str(IMPL))

PRIMARY = 'ABL_RENAL_ONLY'
ARMS = (PRIMARY, 'ABL_KIDNEY_FIRST', 'ABL_BALANCED')
THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
SCORE_FIELDS = {'fold', 'group', 'time', 'cause', 'recipient', 'donor_status', 'stratum', 'pair', 'lab', 'binary'}


def _gate(run_dir):
    from v8_renal.lanes import approved_private_root
    from v8_renal.worker_contract import require_floor, validate_private_path
    from v7_sota.release import v8_1_bundle_fingerprint, verify_frozen, numerical_pools_are_single

    root = approved_private_root()
    resolved = validate_private_path(run_dir, root, must_exist=True)
    if (resolved.parent != root.resolve() or not resolved.is_dir()
            or not re.fullmatch(r'\d{8}T\d{6}Z(?:-[A-Za-z0-9_-]+)?', resolved.name)):
        raise ValueError('use a timestamped local run directly under the approved private root')
    free = require_floor(0)
    report = verify_frozen()
    total = report['v4_files_verified'] + sum(report['v5_v6_files_verified'].values())
    if total != 120:
        raise RuntimeError(f'frozen contract violated: {total}/120')
    if any(os.environ.get(k) != '1' for k in THREADS) or not numerical_pools_are_single():
        raise RuntimeError('worker requires single-thread numerical pools')
    return {'run_dir': str(resolved), 'free_kib': free, 'bundle': v8_1_bundle_fingerprint()}


def _guard():
    from v7_sota.release import RssGuard
    from v8_renal.worker_contract import RSS_STOP_BYTES, check_native_peak

    rss = RssGuard(RSS_STOP_BYTES / (1 << 30), interval_seconds=.25)

    def check(*, force=False):
        return check_native_peak(rss(force=force))

    check(force=True)
    return check


def _relative(run, path):
    return Path(path).relative_to(run).as_posix()


def _private(run, name):
    from v8_renal.worker_contract import validate_private_path

    return validate_private_path(run/name, run)


def _json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
    return path


def _receipt(run, stage, arm, fold, inputs, paths, gate, note, start):
    from v8_renal.worker_contract import complete_stage, sha_file

    outputs = {_relative(run, p): sha_file(_private(run, _relative(run, p))) for p in paths}
    last = _gate(run)
    if last['bundle'] != gate['bundle']:
        raise RuntimeError('worker bundle changed during the stage')
    complete_stage(run, stage, arm, fold, inputs=inputs, outputs=outputs, bundle=gate['bundle'],
                   wall_seconds=perf_counter()-start, peak_bytes=_guard()(force=True), note=note)
    return {'stage': stage, 'arm': arm, 'fold': fold}


def _predecessor(run, gate, stage, arm, fold=None):
    from v8_renal.worker_contract import receipt_path, resume_checked, sha_file

    name = receipt_path(run, stage, arm, fold).name
    path = _private(run, name)
    if not path.is_file():
        raise ValueError(f'{stage} predecessor did not complete')
    inputs = json.loads(path.read_text(encoding='utf-8'))['inputs']
    proof = resume_checked(run, stage, arm, fold, inputs=inputs, bundle=gate['bundle'])
    return proof, {name: sha_file(path)}


def _read_shard(run, proof, lane, name, *, fields=None):
    from v7_sota.registry_shards import read_study_shard, study_shard_path

    rel = _relative(run, study_shard_path(run, lane, name))
    if rel not in proof['outputs']:
        raise ValueError('required stage shard not declared in its predecessor')
    return read_study_shard(run, lane, name, digest=proof['outputs'][rel], fields=fields)


def _settings(gate, arm):
    from v7_sota.registry import renal_config
    from v7_sota.release import configurations
    from v8_renal.worker_contract import sha_file

    legacy, cfg = configurations()
    cfg['registry']['clinical_clock_sensitivity'] = False
    cfg['registry']['phase2c_poisson_diagnostic'] = True
    options = renal_config(cfg, arm, 'cpu')
    if (legacy['folds'] != 5 or options['renal_4d']['torch_budget_cpu'] != 96
            or options['torch']['microbatch'] != 64 or options['renal_4d']['bootstrap_draws'] != 3999):
        raise ValueError('private worker configuration differs from locked CPU budget or inference design')
    conf = {'code_sha256': gate['bundle'], 'protocol_sha256': sha_file(HERE/'protocol.json'),
            'protocol': 'v8', 'seeds': [legacy['seed']], 'analysis_lane': 'renal_only',
            'evaluation': cfg['renal_4d']['evaluation']}
    return legacy, options, conf


def stage_audit(run, arm, gate, a):
    from v7_sota.registry_inputs import write_registry_shards
    from v7_sota.release import configurations, unsynced_path
    from v8_renal.worker_contract import sha_file

    start = perf_counter()
    if any(_private(run, name).exists() for name in ('shards', 'audit.json')):
        raise ValueError('unfinished audit artifacts are create-only; use a fresh timestamped run')
    paths = tuple(unsynced_path(p, REPO, must_exist=True) for p in a.star_archives)
    archive = unsynced_path(a.audit_zip, REPO, must_exist=True)
    cache = unsynced_path(a.v6_cache, REPO, must_exist=True)
    legacy, cfg = configurations()
    cfg['registry']['clinical_clock_sensitivity'] = a.clock_sensitivity
    guard = _guard()
    audit, source = write_registry_shards(paths, archive, run, cache, legacy, cfg, guard=guard, full=False)
    if audit['prefit']['status'] != 'completed':
        raise AssertionError('guarded shard audit did not complete')
    inputs = {f'archive{i}': digest for i, digest in enumerate(source['archive_sha256'])}
    inputs['audit_zip'] = sha_file(archive)
    inputs['v6_cache_manifest'] = source['v6_manifest_sha256']
    inputs['clock_scope'] = 'strict-and-proxy' if a.clock_sensitivity else 'strict'
    out = _json(_private(run, 'audit.json'), {'audit': audit, 'source': source})
    manifests = sorted(_private(run, 'shards').glob('*/*/manifest.json'))
    return _receipt(run, 'audit', arm, None, inputs, [out, *manifests], gate,
                    'immutable arrays and global fold tickets; no fit', start)


def stage_fit(run, arm, gate, a):
    from v7_sota.registry import fit_fold
    from v7_sota.registry_shards import write_study_shard
    from v8_renal.ablation import arm_families
    from v8_renal.lanes import AUXILIARY

    start, guard = perf_counter(), _guard()
    audit, inputs = _predecessor(run, gate, 'audit', PRIMARY)
    source = json.loads(_private(run, 'audit.json').read_text(encoding='utf-8'))['source']
    legacy, options, conf = _settings(gate, arm)
    studies = {n: _read_shard(run, audit, 'strict', n) for n in arm_families(arm)}
    work = _private(run, Path('arms')/arm)
    work.mkdir(parents=True, exist_ok=True)
    fitted = fit_fold(studies, legacy, options, work, conf, source, 'cpu', False, conf['seeds'], a.fold,
                      arm=arm, guard=guard, defer_score=True)
    if arm == PRIMARY:
        for entry in fitted['stats']['kidney']['fit_receipts']:
            if any(entry['task_unit_draws_this_run'][n] != 0 for n in AUXILIARY):
                raise AssertionError('primary fit drew a non-renal unit')
    manifest = write_study_shard(run, 'fit', f'{arm}-f{a.fold}', fitted)
    checkpoints = [work/'checkpoints-v7'/f'joint-{a.fold}-{seed}.pt' for seed in conf['seeds']]
    return _receipt(run, 'fit', arm, a.fold, inputs, [manifest, *checkpoints], gate,
                    'one registered outer fold; checkpoint and fitted references', start)


def _paired_rows(shards, studies):
    import numpy as np

    paired = {}
    for name in ('kidney', 'living'):
        blocks = [s for s in shards if s['matched_risk'].get(name, {}).get(365)]
        if not blocks:
            continue
        base = np.concatenate([v for s in blocks for v in s['matched_risk'][name][365]])
        model = np.concatenate([v for s in blocks for v in s['models'][name][365]])
        if not np.array_equal(base[:, :2], model[:, [0, 2]]):
            raise ValueError('paired scoring outcomes or weights changed')
        paired[name] = (model[:, 1], base[:, 0], base[:, 1], np.concatenate([
            v for s in blocks for v in s['paired_groups'][name, 365]]))
    recovery = [v for s in shards for v in s['neural_binary'].get('recovery', {}).get((1, 'ensemble'), [])]
    if recovery:
        v = np.concatenate(recovery)
        paired['recovery'] = (v[:, 1], v[:, 0], np.ones(len(v)), studies['recovery']['group'][v[:, 2].astype(int)])
    return paired


def stage_score(run, arm, gate, a):
    from v7_sota.registry import merge_fold_scores, score_saved_fold
    from v7_sota.registry_shards import write_study_shard
    from v8_renal.lanes import RENAL_TRAIN

    start, guard = perf_counter(), _guard()
    audit, inputs = _predecessor(run, gate, 'audit', PRIMARY)
    legacy, options, _ = _settings(gate, arm)
    fields = SCORE_FIELDS if a.fold is not None else {'group', 'binary', 'lab', 'pair'}
    studies = {n: _read_shard(run, audit, 'strict', n, fields=fields) for n in RENAL_TRAIN}
    if a.fold is not None:
        fit, links = _predecessor(run, gate, 'fit', arm, a.fold)
        inputs.update(links)
        fitted = _read_shard(run, fit, 'fit', f'{arm}-f{a.fold}')
        work = _private(run, Path('arms')/arm/'checkpoints-v7')
        scored = score_saved_fold(studies, legacy, options, fitted, work, arm=arm, guard=guard)
        manifest = write_study_shard(run, 'score', f'{arm}-f{a.fold}', scored)
        return _receipt(run, 'score', arm, a.fold, inputs, [manifest], gate,
                        'chosen fold checkpoint; registered score, bands and attribution', start)
    shards = []
    for f in range(legacy['folds']):
        part, links = _predecessor(run, gate, 'score', arm, f)
        inputs.update(links)
        shards.append(_read_shard(run, part, 'score', f'{arm}-f{f}'))
    if [s['fold'] for s in shards] != list(range(5)):
        raise ValueError('fold merger requires all distinct locked outer folds in ticket order')
    cohorts = merge_fold_scores(studies, legacy, options, shards, arm=arm)
    status = 'completed' if all(v['status'] == 'measured' for v in cohorts.values()) else 'partial'
    out = _json(_private(run, f'fit-{arm}.json'), dict(arm=arm, bundle=gate['bundle'], cohorts=cohorts, status=status))
    manifest = write_study_shard(run, 'paired', arm, _paired_rows(shards, studies))
    return _receipt(run, 'score', arm, None, inputs, [out, manifest], gate, 'merge only; no model fit', start)


def stage_renal_eval(run, arm, gate, a):
    from v7_sota.registry import kidney_clock_sensitivity, run_renal_eval
    from v7_sota.release import renal_registry_gates
    from v8_renal.worker_contract import sha_file

    start, guard = perf_counter(), _guard()
    audit, inputs = _predecessor(run, gate, 'audit', PRIMARY)
    score, links = _predecessor(run, gate, 'score', arm)
    inputs.update(links)
    legacy, options, conf = _settings(gate, arm)
    primary = {}
    peaks = [audit['peak_bytes'], score['peak_bytes']]
    for f in range(legacy['folds']):
        fit, links = _predecessor(run, gate, 'fit', arm, f)
        inputs.update(links)
        scored, _ = _predecessor(run, gate, 'score', arm, f)
        peaks.extend([fit['peak_bytes'], scored['peak_bytes']])
        primary.update({k: v for k, v in fit['outputs'].items() if k.endswith('.pt')})
    if len(primary) != legacy['folds']*len(conf['seeds']):
        raise ValueError('missing frozen source checkpoint identity')
    studies = {n: _read_shard(run, audit, 'strict', n) for n in
               ('recovery', 'kidney', 'living', 'thoracic90', 'thoracic365')}
    studies['cni_primary'] = _read_shard(run, audit, 'cni', 'cni_primary')
    optional = [('cni', 'cni_secondary')]
    if a.clock_sensitivity:
        if audit['inputs']['clock_scope'] != 'strict-and-proxy':
            raise ValueError('clock sensitivity requires a separately admitted recorded-date shard')
        optional.append(('cni-proxy', 'cni_proxy'))
    for lane, name in optional:
        if f'shards/{lane}/{name}/manifest.json' in audit['outputs']:
            studies[name] = _read_shard(run, audit, lane, name)
    source = json.loads(_private(run, 'audit.json').read_text(encoding='utf-8'))['source']
    records = json.loads(_private(run, f'fit-{arm}.json').read_text(encoding='utf-8'))['cohorts']
    records = run_renal_eval(studies, legacy, options, run, conf, source, records, arm=arm, device='cpu',
                             bf16=False, seeds=conf['seeds'], guard=guard)
    if {k: sha_file(_private(run, k)) for k in primary} != primary:
        raise AssertionError('SCr transfer modified a frozen primary checkpoint')
    records['renal_transfer']['primary_checkpoint_unchanged'] = True
    ancillary = {k: records[k] for k in ('recovery', 'thoracic_cni', 'renal_transfer')}
    if a.clock_sensitivity:
        cni_proxy = records['thoracic_cni'].get('recorded_visit_date_sensitivity')
        prediction = {'status': 'blocked', 'reason': 'no separately admitted kidney date-proxy view'}
        if 'shards/date-proxy/kidney/manifest.json' in audit['outputs']:
            proxy = _read_shard(run, audit, 'date-proxy', 'kidney')
            prediction = kidney_clock_sensitivity(studies['kidney'], proxy, legacy, options, guard=guard)
        ancillary['clock_sensitivity'] = {
            'status': 'measured' if prediction['status'] == 'measured' or (cni_proxy and cni_proxy['status'] == 'measured') else 'blocked',
            'scope': 'non-primary recorded-date sensitivity, not established availability',
            'prediction_sensitivity': prediction}
    gates = renal_registry_gates(records, max(*peaks, guard(force=True)), options['renal_4d'])
    status = 'completed' if all(records[n]['status'] == 'measured' for n in records) else 'partial'
    out = _json(_private(run, f'renal-eval-{arm}.json'),
                dict(arm=arm, bundle=gate['bundle'], cohorts=ancillary, status=status, gates=gates))
    inputs['clock_scope'] = 'strict-and-proxy' if a.clock_sensitivity else 'strict'
    return _receipt(run, 'renal-eval', arm, None, inputs, [out], gate,
                    'CNI/recovery/recipient SCr; checkpoints verified unchanged', start)


def stage_contrasts(run, arm, gate, a):
    import numpy as np
    from v7_sota.release import configurations
    from v8_renal.ablation import paired_arms
    from v8_renal.lanes import RENAL_TRAIN
    from v8_renal.paired import paired_component_delta

    start, inputs, arms = perf_counter(), {}, {}
    legacy, cfg = configurations()
    for name in ARMS:
        score, links = _predecessor(run, gate, 'score', name)
        inputs.update(links)
        arms[name] = _read_shard(run, score, 'paired', name)
    status = {n: 'measured' if set(v) == set(RENAL_TRAIN) else 'blocked' for n, v in arms.items()}
    record = {'bundle': gate['bundle'], 'arms': status, 'status': 'blocked'}
    if 'blocked' not in status.values():
        lock = cfg['renal_4d']
        boot = dict(n_boot=lock['bootstrap_draws'], seed=legacy['seed']+lock['bootstrap_seed_offset'])
        vs_balanced = paired_arms(arms, **boot)
        vs_first = {}
        for name, (base, y, w, g) in arms[ARMS[1]].items():
            p, yp, wp, gp = arms[PRIMARY][name]
            if not all(np.array_equal(u, v) for u, v in zip((y, w, g), (yp, wp, gp), strict=True)):
                raise ValueError('prespecified renal-only contrast lacks common tickets and weights')
            vs_first[name] = paired_component_delta(p, base, y, w, g, **boot)
        record.update(status='measured', contrasts_vs_balanced=vs_balanced, renal_only_vs_kidney_first=vs_first)
    out = _json(_private(run, 'contrasts.json'), record)
    return _receipt(run, 'contrasts', arm, None, inputs, [out], gate, 'paired donor-component contrasts', start)


def stage_publish(run, arm, gate, a):
    from v7_sota.worker_support import render_private_bundle

    start, inputs = perf_counter(), {}
    for stage in ('score', 'renal-eval'):
        _, links = _predecessor(run, gate, stage, arm)
        inputs.update(links)
    summary = render_private_bundle(run, arm=arm)
    return _receipt(run, 'publish', arm, None, inputs, [_private(run, p) for p in summary['outputs']], gate,
                    'publication outputs stay inside the approved run', start)


STAGES = dict(audit=stage_audit, fit=stage_fit, score=stage_score, publish=stage_publish,
              contrasts=stage_contrasts, **{'renal-eval': stage_renal_eval})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=tuple(STAGES))
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--arm', default=PRIMARY, choices=ARMS)
    parser.add_argument('--fold', type=int, choices=range(5))
    parser.add_argument('--star-archives', type=Path, nargs=4)
    parser.add_argument('--audit-zip', type=Path)
    parser.add_argument('--v6-cache', type=Path)
    parser.add_argument('--clock-sensitivity', action='store_true')
    a = parser.parse_args(argv)
    if a.stage == 'fit' and a.fold is None or a.fold is not None and a.stage not in {'fit', 'score'}:
        parser.error('fit requires --fold; score without --fold merges; other stages do not accept --fold')
    if a.stage == 'audit':
        if a.arm != PRIMARY or not all((a.star_archives, a.audit_zip, a.v6_cache)):
            parser.error('audit is shared; provide four STAR archives, audit ZIP and the frozen cache')
    elif any((a.star_archives, a.audit_zip, a.v6_cache)):
        parser.error('only audit accepts raw private input paths')
    if a.stage not in {'audit', 'renal-eval'} and a.clock_sensitivity:
        parser.error('only audit and renal-eval may use the separate recorded-date path')
    try:
        gate = _gate(a.work_dir)
        result = STAGES[a.stage](Path(gate['run_dir']), a.arm, gate, a)
        print(json.dumps({'status': 'completed', **result}, sort_keys=True), flush=True)
        return 0
    except MemoryError as exc:
        print(json.dumps({'status': 'blocked', 'reason': str(exc)}), file=sys.stderr)
        return 4
    except (OSError, ValueError, RuntimeError, AssertionError) as exc:
        print(json.dumps({'status': 'blocked', 'stage': a.stage, 'reason': f'{type(exc).__name__}: {exc}'}),
              file=sys.stderr)
        return 3


if __name__ == '__main__':
    sys.exit(main())
