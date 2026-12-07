"""Single-coordinator private STAR worker runner for Renal-4D Final v8.1.

This entry point is deliberately stdlib-only until every preflight passes: it validates the
approved timestamped run directory, re-checks the host free-physical floor (2,228,224 KiB),
``verify_frozen()`` (120/120) and the ``v8_1_bundle_fingerprint()`` before the first STAR file is
opened and again at every stage boundary. It runs exactly ONE heavy child process at a time
(``renal_worker.py --stage {audit,fit,score,renal-eval,publish}``), polls the child working set
and host available memory every 250 ms, tears the child down before launching the next stage,
and verifies every declared SHA-256 output before continuing.

A stage that would exceed any guard stops cleanly with an explicit pending/blocked status; no
short fit, cohort substitution or threshold change is ever made to keep going.

Usage (after freeing RAM so that free physical memory >= 2,228,224 KiB):

    python -I -B 06_Experiments/Unified/v7_a100/run_v8_workers.py \\
        --work-dir C:/Users/kamle/pan_optn_private_work/v7-sota/<UTC-tag> \\
        --star-archives <DATA1.zip> <DATA2.zip> <DATA3.zip> <DATA4.zip> \\
        --audit-zip <STAR_Part002_Inventory.zip> --v6-cache <read-only v6 cache> \\
        --arm ABL_RENAL_ONLY --stages audit fit score renal-eval publish

Every private artifact stays inside the approved timestamped directory.
"""
import argparse
from ctypes import POINTER, Structure, WinDLL, byref, c_size_t, c_ulonglong, sizeof, wintypes
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
IMPL = REPO/'05_Implementation'
if str(IMPL) not in sys.path:
    sys.path.insert(0, str(IMPL))

FLOOR_KIB = 2_228_224
RSS_STOP_BYTES = int(1.5 * (1 << 30))
WORKER_ACCEPTANCE_BYTES = 1_100 * (1 << 20)
POLL_SECONDS = .25
WINDOWS = os.name == 'nt'

if WINDOWS:
    class _Memory(Structure):
        _fields_ = [('size', wintypes.DWORD), ('load', wintypes.DWORD), ('total', c_ulonglong),
                    ('available', c_ulonglong), ('other', c_ulonglong*5)]

    class _Counters(Structure):
        _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD), ('peak', c_size_t),
                    ('ws', c_size_t), ('other', c_size_t*6)]

    _K = WinDLL('kernel32', use_last_error=True)
    _K.GetCurrentProcess.restype = wintypes.HANDLE
    _K.GlobalMemoryStatusEx.argtypes = (POINTER(_Memory),)
    _K.GlobalMemoryStatusEx.restype = wintypes.BOOL
    _P = WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
    _P.argtypes = (wintypes.HANDLE, POINTER(_Counters), wintypes.DWORD)
    _P.restype = wintypes.BOOL


def free_physical_kib():
    if WINDOWS:
        from ctypes import WinError

        info = _Memory(size=sizeof(_Memory))
        if not _K.GlobalMemoryStatusEx(byref(info)):
            raise WinError()
        return int(info.available // 1024)
    fields = dict(row.split(':', 1) for row in Path('/proc/meminfo').read_text().splitlines())
    return int(fields['MemAvailable'].split()[0])


def working_set_bytes(pid):
    if not WINDOWS:
        try:
            return int(Path(f'/proc/{pid}/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
        except (FileNotFoundError, ProcessLookupError):
            return 0
    from ctypes import WinError

    kernel = WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        raise WinError()
    try:
        counters = _Counters(cb=sizeof(_Counters))
        if not _P(handle, byref(counters), sizeof(_Counters)):
            raise WinError()
        return int(counters.peak)
    finally:
        kernel.CloseHandle(handle)


def bundle_fingerprint():
    from v7_sota.release import v8_1_bundle_fingerprint

    return v8_1_bundle_fingerprint()


def frozen_ok():
    from v7_sota.release import verify_frozen

    report = verify_frozen()
    total = report['v4_files_verified'] + sum(report['v5_v6_files_verified'].values())
    if total != 120:
        raise RuntimeError(f'frozen contract violated: {total}/120')
    return total


def preflight(run_dir, *, must_exist=True):
    """Check the live launch floor before any archive I/O or process launch."""
    free = free_physical_kib()
    if free < FLOOR_KIB:
        raise MemoryError(f'private run not launched: {free:,} KiB free physical memory; '
                          f'requires {FLOOR_KIB:,} KiB. No STAR archive was opened.')
    from v8_renal.worker_contract import validate_private_path
    from v8_renal.lanes import approved_private_root
    from v7_sota.release import numerical_pools_are_single

    root = approved_private_root()
    resolved = validate_private_path(run_dir, root, must_exist=must_exist)
    if resolved.parent != root.resolve() or not re.fullmatch(r'\d{8}T\d{6}Z(?:-[A-Za-z0-9_-]+)?', resolved.name):
        raise ValueError('use a timestamped run directly under the approved private root')
    if frozen_ok() != 120 or not numerical_pools_are_single():
        raise RuntimeError('frozen tree and one-thread numerical pools are required')
    return {'run_dir': str(resolved), 'free_kib': free, 'bundle': bundle_fingerprint()}


def launch_child(job, run_dir, args, log_dir, bundle):
    """One heavy child, polled every 250 ms, reaped even on guard failure."""
    stage, arm, fold = job
    tag = f'{stage}-{arm}' + (f'-f{fold}' if fold is not None else '')
    attempt = Path(mkdtemp(prefix=tag+'-', dir=log_dir))
    log, err = attempt/'stdout.log', attempt/'stderr.log'
    command = [sys.executable, '-I', '-B', str(HERE/'renal_worker.py'), '--stage', stage,
               '--work-dir', str(run_dir), '--arm', arm, *args]
    if fold is not None:
        command.extend(['--fold', str(fold)])
    started = perf_counter()
    low = free_physical_kib()
    if low < FLOOR_KIB:
        raise MemoryError(f'private child not launched: {low:,} KiB free; requires {FLOOR_KIB:,} KiB')
    peak = 0
    with log.open('x', encoding='utf-8') as out, err.open('x', encoding='utf-8') as problems:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=problems,
                                 env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                                          MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', TEMP=str(attempt),
                                          TMP=str(attempt), TMPDIR=str(attempt), MPLCONFIGDIR=str(attempt)),
                                 cwd=str(run_dir))
        try:
            while child.poll() is None:
                try:
                    child.wait(timeout=POLL_SECONDS)
                except subprocess.TimeoutExpired:
                    pass
                if child.poll() is not None:
                    break
                try:
                    ws = working_set_bytes(child.pid)
                except OSError:
                    if child.poll() is not None:
                        break
                    child.terminate()
                    raise RuntimeError(f'{stage}: child handle vanished mid-run')
                peak = max(peak, ws)
                host = free_physical_kib()
                low = min(low, host)
                if host < FLOOR_KIB and child.poll() is None:
                    child.terminate()
                    child.wait(timeout=30)
                    raise MemoryError(f'{stage}: host free memory fell to {host:,} KiB < {FLOOR_KIB:,}; '
                                      'the child was stopped, not adjusted')
                if peak > RSS_STOP_BYTES and child.poll() is None:
                    child.terminate()
                    child.wait(timeout=30)
                    raise MemoryError(f'{stage}: native working-set peak {peak:,} bytes exceeded '
                                      f'the {RSS_STOP_BYTES:,}-byte guard')
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    wall = perf_counter() - started
    if child.returncode != 0:
        raise RuntimeError(f'{tag}: child exited {child.returncode}; see the private stage log')
    receipt = _completed(run_dir, job, bundle)
    if receipt is None:
        raise RuntimeError(f'{tag}: no verified completion receipt')
    peak = max(peak, receipt['peak_bytes'])
    report = {'stage': stage, 'arm': arm, 'fold': fold, 'exit_code': child.returncode, 'wall_seconds': wall,
              'peak_working_set_bytes': peak, 'host_free_kib_min': low}
    if peak > WORKER_ACCEPTANCE_BYTES:
        raise MemoryError(f'{tag}: worker peak {peak:,} bytes exceeds the 1,100 MiB acceptance ceiling')
    with (attempt/'supervisor.json').open('x', encoding='utf-8') as out:
        json.dump(report, out, sort_keys=True, allow_nan=False)
    return report


ARMS = ('ABL_RENAL_ONLY', 'ABL_KIDNEY_FIRST', 'ABL_BALANCED')
STAGES = ('audit', 'fit', 'score', 'renal-eval', 'contrasts', 'publish')


def jobs_for(stages, arm, *, fold=None):
    jobs = []
    if arm not in ARMS:
        raise ValueError('unknown arm')
    if fold is not None and (fold not in range(5) or set(stages) - {'fit', 'score'}):
        raise ValueError('--fold limits only fit and score to one locked fold')
    for stage in stages:
        if stage not in STAGES:
            raise ValueError('unknown stage: '+stage)
        if stage in ('fit', 'score'):
            jobs.extend((stage, arm, f) for f in (range(5) if fold is None else (fold,)))
            if stage == 'score' and fold is None:
                jobs.append((stage, arm, None))
        else:
            jobs.append((stage, ARMS[0] if stage in ('audit', 'contrasts') else arm, None))
    if len(jobs) != len(set(jobs)):
        raise ValueError('duplicate stage request')
    return jobs


def _child_args(a, stage):
    args = []
    if stage == 'audit':
        if not all((a.star_archives, a.audit_zip, a.v6_cache)):
            raise ValueError('audit requires four STAR archives, the audit ZIP and the read-only cache')
        args.extend(['--star-archives', *(str(p.absolute()) for p in a.star_archives),
                     '--audit-zip', str(a.audit_zip.absolute()), '--v6-cache', str(a.v6_cache.absolute())])
    if a.clock_sensitivity and stage in ('audit', 'renal-eval'):
        args.append('--clock-sensitivity')
    return args


def _completed(run_dir, job, bundle):
    from v8_renal.worker_contract import receipt_path, resume_checked, sha_file, validate_private_path

    path = validate_private_path(receipt_path(run_dir, *job), run_dir)
    if not path.is_file():
        return None
    inputs = json.loads(path.read_text(encoding='utf-8'))['inputs']
    for name, digest in inputs.items():
        if name.endswith('.receipt.json'):
            if Path(name).name != name or sha_file(validate_private_path(run_dir/name, run_dir, must_exist=True)) != digest:
                raise ValueError('resume refused: upstream receipt changed')
    return resume_checked(run_dir, *job, inputs=inputs, bundle=bundle)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Renal-4D single-coordinator isolated worker runner')
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--star-archives', type=Path, nargs=4)
    parser.add_argument('--audit-zip', type=Path)
    parser.add_argument('--v6-cache', type=Path)
    parser.add_argument('--arm', choices=ARMS, default=ARMS[0])
    parser.add_argument('--fold', type=int, choices=range(5))
    parser.add_argument('--stages', nargs='+', choices=STAGES, default=['audit', 'fit', 'score', 'renal-eval', 'publish'])
    parser.add_argument('--clock-sensitivity', action='store_true')
    parser.add_argument('--all-arms', action='store_true', help='after primary evaluation, run the two optional fitting arms serially')
    parser.add_argument('--preflight-only', action='store_true')
    a = parser.parse_args(argv)
    try:
        jobs = jobs_for(a.stages, a.arm, fold=a.fold)
        if a.all_arms:
            if a.arm != ARMS[0] or a.fold is not None or 'renal-eval' not in a.stages:
                raise ValueError('--all-arms requires an unrestricted primary renal-eval plan')
            jobs = [j for j in jobs if j[0] not in ('publish', 'contrasts')] + [
                j for arm in ARMS[1:] for j in jobs_for(('fit', 'score'), arm)] + [('contrasts', ARMS[0], None)] + [
                j for j in jobs if j[0] == 'publish']
        args_by_stage = {stage: _child_args(a, stage) for stage, _, _ in jobs} if not a.preflight_only else {}
        report = preflight(a.work_dir, must_exist=False)
        if a.preflight_only:
            print(json.dumps({'status': 'ready', **report}))
            return 0
        from v8_renal.worker_contract import sha_file, validate_private_path
        from v7_sota.release import unsynced_path

        run = Path(report['run_dir'])
        run.mkdir(exist_ok=True)
        trial = validate_private_path(run/'coordinator.lock', run)
        logs = validate_private_path(run/'logs', run)
        logs.mkdir(exist_ok=True)
        bundle = report['bundle']
        with trial.open('x', encoding='utf-8') as lock:
            lock.write(str(os.getpid()))
        try:
            results = []
            session = Path(mkdtemp(prefix='coordinator-', dir=logs))
            with (session/'stages.jsonl').open('x', encoding='utf-8') as journal:
                for stage, arm, fold in jobs:
                    job = (stage, arm, fold)
                    if preflight(run)['bundle'] != bundle:
                        raise RuntimeError('the executable bundle changed mid-run')
                    existing = _completed(run, job, bundle)
                    if existing:
                        clock = 'strict-and-proxy' if a.clock_sensitivity else 'strict'
                        if stage in ('audit', 'renal-eval') and existing['inputs']['clock_scope'] != clock:
                            raise ValueError('resume refused: strict/proxy scope changed')
                        if stage == 'audit':
                            got = sorted(sha_file(unsynced_path(p, REPO, must_exist=True)) for p in a.star_archives)
                            old = sorted(v for k, v in existing['inputs'].items() if k.startswith('archive'))
                            audit_hash = sha_file(unsynced_path(a.audit_zip, REPO, must_exist=True))
                            cache_hash = sha_file(unsynced_path(a.v6_cache/'manifest.json', REPO, must_exist=True))
                            if got != old or audit_hash != existing['inputs']['audit_zip'] or cache_hash != existing['inputs']['v6_cache_manifest']:
                                raise ValueError('resume refused: a frozen audit input changed')
                        row = {'stage': stage, 'arm': arm, 'fold': fold, 'resumed': True,
                               'peak_working_set_bytes': existing['peak_bytes'], 'wall_seconds': existing['wall_seconds']}
                    else:
                        row = launch_child(job, run, args_by_stage[stage], logs, bundle)
                    results.append(row)
                    journal.write(json.dumps(row, sort_keys=True)+'\n')
                    journal.flush()
                    if stage == 'audit':
                        print(f"Audit accepted: {row['peak_working_set_bytes']} bytes peak; {row['wall_seconds']:.3f} s. "
                              'Fit time is unmeasured; audit timing does not estimate training.', flush=True)
            with (session/'worker_summary.json').open('x', encoding='utf-8') as stream:
                json.dump({'schema': 'renal4d-v8.1-worker-summary', 'bundle': bundle,
                           'stages': results, 'free_kib_pre': report['free_kib']}, stream, sort_keys=True, allow_nan=False)
        finally:
            trial.unlink()
        print(json.dumps({'status': 'completed', 'bundle': bundle, 'stages_completed': len(results)}))
        return 0
    except MemoryError as exc:
        print(json.dumps({'status': 'blocked', 'reason': str(exc)}), file=sys.stderr)
        return 4
    except (ValueError, RuntimeError) as exc:
        print(json.dumps({'status': 'blocked', 'reason': str(exc)}), file=sys.stderr)
        return 3


if __name__ == '__main__':
    sys.exit(main())
