"""Typed private-worker contract: job specs, stage receipts, guards, and the streaming lock.

This module holds no model code. It is the single vocabulary shared by the coordinator
(`run_v8_workers.py`) and the thin child (`renal_worker.py`):

* :class:`JobSpec` - one allowlisted heavy stage inside one approved timestamped run.
* :class:`StageReceipt` - the create-only proof that a stage finished with declared digests.
* :func:`require_floor` / :func:`check_native_peak` - the RAM floor (2,228,224 KiB free
  physical memory) and the per-worker native peak ceiling (1,100 MiB); a Python heap number
  can never substitute for either.
* :func:`validate_private_path` - lstat-first containment inside the approved private root.
* :class:`SequentialRunner` - exactly one heavy child at a time, reaped before the next.
* :func:`streaming_lock` - memory-bounded, disk-backed union-find that must reproduce
  :class:`v8_renal.lanes.FoldLock` tickets byte-for-byte before any renal filtering.

All functions are pure or filesystem-local; nothing here opens a STAR archive.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

FLOOR_KIB = 2_228_224
RSS_STOP_BYTES = int(1.5 * (1 << 30))
WORKER_ACCEPTANCE_BYTES = 1_100 * (1 << 20)
STAGES = ('audit', 'fit', 'score', 'renal-eval', 'contrasts', 'publish')
ARMS = ('ABL_RENAL_ONLY', 'ABL_KIDNEY_FIRST', 'ABL_BALANCED')
RECEIPT_KEYS = {'schema', 'stage', 'arm', 'fold', 'inputs', 'outputs', 'bundle', 'status',
                'exit_code', 'peak_bytes', 'wall_seconds', 'note'}


def project_root():
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class JobSpec:
    """One allowlisted heavy stage: what to run, on which arm/fold, under which approvals."""
    stage: str
    run_dir: str
    arm: str = 'ABL_RENAL_ONLY'
    fold: int | None = None
    scope: str = 'renal_only'
    floor_kib: int = FLOOR_KIB
    acceptance_bytes: int = WORKER_ACCEPTANCE_BYTES

    def __post_init__(self):
        if self.stage not in STAGES:
            raise ValueError('unknown worker stage: ' + repr(self.stage))
        if self.arm not in ARMS:
            raise ValueError('unknown ablation arm: ' + repr(self.arm))
        if self.scope not in {'renal_only', 'aux_ablation', 'clock_sensitivity'}:
            raise ValueError('unknown worker scope: ' + repr(self.scope))
        if self.floor_kib != FLOOR_KIB:
            raise ValueError('the private host floor is locked at 2,228,224 KiB')
        if self.acceptance_bytes > WORKER_ACCEPTANCE_BYTES or self.acceptance_bytes <= 0:
            raise ValueError('the per-worker acceptance ceiling cannot exceed 1,100 MiB')

    def as_dict(self):
        return {'stage': self.stage, 'run_dir': self.run_dir, 'arm': self.arm, 'fold': self.fold,
                'scope': self.scope, 'floor_kib': self.floor_kib,
                'acceptance_bytes': self.acceptance_bytes}


@dataclass
class StageReceipt:
    """Create-only completion proof for one stage of one arm/fold inside one run."""
    run: str
    stage: str
    arm: str
    fold: int | None
    inputs: dict
    outputs: dict
    bundle: str
    status: str
    exit_code: int
    peak_bytes: int
    wall_seconds: float
    note: str = ''

    SCHEMA = 'renal4d-v8.1-worker-receipt'

    def as_dict(self):
        return {'schema': self.SCHEMA, 'stage': self.stage, 'arm': self.arm, 'fold': self.fold,
                'inputs': dict(sorted(self.inputs.items())),
                'outputs': dict(sorted(self.outputs.items())), 'bundle': self.bundle,
                'status': self.status, 'exit_code': int(self.exit_code),
                'peak_bytes': int(self.peak_bytes), 'wall_seconds': float(self.wall_seconds),
                'note': self.note}

    def write(self, path):
        path = Path(path)
        with path.open('x', encoding='utf-8') as stream:
            json.dump(self.as_dict(), stream, indent=1, sort_keys=True, allow_nan=False)
            stream.write('\n')
        return path


def sha_file(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def require_floor(size_bytes, *, floor_kib=FLOOR_KIB, free_kib=None):
    """Trip on the free-physical floor before any input of ``size_bytes`` is opened."""
    if free_kib is None:
        from v7_sota.release import free_physical_kib

        free_kib = free_physical_kib()
    if int(free_kib) < int(floor_kib):
        raise MemoryError(f'private run not opened: {int(free_kib):,} KiB free physical memory '
                          f'< required {int(floor_kib):,} KiB; no archive or input was read')
    return int(free_kib)


def check_native_peak(peak_bytes, acceptance_bytes=WORKER_ACCEPTANCE_BYTES, *, heap_bytes=None):
    """Fail fast on the native high-water mark; a small Python heap never masks a spike."""
    if peak_bytes is None:
        raise MemoryError('native peak is unavailable; a worker without a measured peak cannot pass')
    if int(peak_bytes) > int(acceptance_bytes):
        raise MemoryError(f'native working-set peak {int(peak_bytes):,} bytes exceeds the '
                          f'{int(acceptance_bytes):,}-byte per-worker acceptance ceiling')
    return int(peak_bytes)


def validate_private_path(path, private_root, *, must_exist=False):
    """lstat-first containment: inside the approved root, never OneDrive/UNC/streams/links."""
    from v8_renal.lanes import unsynced_path

    return unsynced_path(path, project_root(), private_root=private_root, must_exist=must_exist)


def assert_disjoint_roles(*arrays):
    if len(arrays) < 2:
        raise ValueError('role disjointness needs at least the proper and calibration roles')
    roles = dict(zip(('proper', 'cal', 'test'), (np.asarray(a) for a in arrays)))
    names = list(roles)
    for i, name in enumerate(names):
        for other in names[i+1:]:
            if np.intersect1d(roles[name], roles[other]).size:
                raise ValueError(f'role overlap between {name} and {other} before any scaler fit')
    return True


def check_components_consistent(group, fold):
    """A frozen component may never cross cohorts or folds."""
    g, f = np.asarray(group), np.asarray(fold)
    if g.shape != f.shape or g.ndim != 1:
        raise ValueError('component tickets are not row aligned')
    order = np.argsort(g, kind='stable')
    if np.any((g[order][1:] == g[order][:-1]) & (f[order][1:] != f[order][:-1])):
        raise ValueError('a locked component crossed cohorts or folds')
    return True


def receipt_path(run, stage, arm, fold):
    tag = f'{stage}-{arm}' + (f'-f{int(fold)}' if fold is not None else '')
    return Path(run)/(tag+'.receipt.json')


def resume_checked(run, stage, arm, fold, *, inputs, bundle):
    """Return a completed receipt only when every declared digest still matches."""
    path = receipt_path(run, stage, arm, fold)
    if not path.is_file():
        return None
    path = validate_private_path(path, run, must_exist=True)
    receipt = json.loads(path.read_text(encoding='utf-8'))
    if (set(receipt) != RECEIPT_KEYS or receipt['schema'] != StageReceipt.SCHEMA
            or receipt['exit_code'] != 0 or not receipt['outputs'] or receipt['peak_bytes'] <= 0
            or receipt['wall_seconds'] < 0.):
        raise ValueError('resume refused: invalid completion receipt')
    check_native_peak(receipt['peak_bytes'])
    if receipt.get('status') != 'completed' or receipt.get('stage') != stage or \
            receipt.get('arm') != arm or receipt.get('fold') != fold or receipt.get('bundle') != bundle or \
            receipt.get('inputs') != dict(sorted(inputs.items())):
        raise ValueError('resume refused: stage, arm, fold, bundle or inputs changed')
    for name, digest in receipt['outputs'].items():
        if Path(name).anchor or '..' in Path(name).parts:
            raise ValueError('resume refused: declared output must be a relative path without traversal')
        target = validate_private_path(Path(run)/name, run)
        if not target.is_file() or sha_file(target) != digest:
            raise ValueError('resume refused: declared output digest changed: '+name)
    return receipt


def complete_stage(run, stage, arm, fold, *, inputs, outputs, bundle, wall_seconds, peak_bytes,
                   exit_code=0, note=''):
    """Atomic create-only receipt write after outputs exist; never overwrites."""
    receipt = StageReceipt(run=str(run), stage=stage, arm=arm, fold=fold, inputs=inputs,
                           outputs=outputs, bundle=bundle, status='completed', exit_code=exit_code,
                           peak_bytes=peak_bytes, wall_seconds=wall_seconds, note=note)
    target = receipt_path(run, stage, arm, fold)
    receipt.write(target)
    return target


class WorkerBlocked(RuntimeError):
    """A clean, non-crashing stop: pending/blocked status instead of a truncated fit."""


class SequentialRunner:
    """Exactly one heavy child at a time; the floor is re-checked before every launch."""

    def __init__(self, *, stages, free_kib, spawn, reap, floor_kib=FLOOR_KIB):
        if not stages:
            raise ValueError('the sequential runner needs at least one stage')
        self.stages = tuple(stages)
        self.free_kib = free_kib
        self.spawn = spawn
        self.reap = reap
        self.floor_kib = int(floor_kib)
        self.alive = []

    def run(self, stages):
        alive, done = self.alive, []
        if alive:
            raise RuntimeError('a previous heavy child is still registered; refusing to start another')
        for stage in stages:
            if stage not in self.stages:
                raise ValueError('stage outside the allowlisted sequence: '+repr(stage))
            free = int(self.free_kib())
            if free < self.floor_kib:
                raise MemoryError(f'private run not opened: {free:,} KiB free physical memory '
                                  f'< required {self.floor_kib:,} KiB; no archive or input was read')
            alive.append(stage)
            self.spawn(stage, free, alive)
            self.reap(stage, alive)
            if stage in alive:
                raise RuntimeError('the reap callback must tear the child down before the next launch')
            done.append(stage)
        return done


class _DiskUnionFind:
    """Fixed-size union-find in a flat little-endian int64 file (<0 = own root)."""

    def __init__(self, path, size):
        self.arr = None
        if size == 0:
            Path(path).write_bytes(b'')
        else:
            self.arr = np.memmap(path, dtype='<i8', mode='w+', shape=(size,))
            try:
                self.arr[:] = -1
            except BaseException:
                self.arr = None
                raise

    def find(self, i):
        root = i
        while True:
            parent = int(self.arr[root])
            if parent < 0 or parent == root:
                break
            root = parent
        while i != root:
            parent = int(self.arr[i])
            self.arr[i] = root
            i = parent
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.arr[max(ra, rb)] = min(ra, rb)

    def labels(self, n):
        out = np.empty(n, dtype='<i8')
        for i in range(n):
            out[i] = self.find(i)
        return out

    def close(self):
        # No mapped view escapes this object; releasing the last reference unlocks the file on Windows.
        try:
            if self.arr is not None:
                self.arr.flush()
        finally:
            self.arr = None


def _encode_keys(values):
    import pandas as pd

    a = np.asarray(values)
    if a.dtype.kind in 'iu':
        return pd.factorize(pd.Series(a).where(a > 0), sort=True)[0]
    text = pd.Series(a, dtype='string').str.strip()
    return pd.factorize(text.mask(text.isin(['', '.', '0'])), sort=True)[0]


def streaming_lock(tables, seed, nfold, *, work, chunk=4096):
    """Disk-backed global donor-recipient lock matching ``FoldLock.from_edges`` byte-for-byte.

    ``tables`` is an iterable of {'name', 'recipient', 'donor', 'stratum'} arrays in the order
    they are concatenated for the global graph. Unique recipient keys occupy nodes 0..nR-1 and
    donor keys nR.. in pandas factorize order (exactly like the frozen
    ``v6_pan_optn.contracts.components``); union pairs stream into a mapped parent array in
    ``chunk`` batches, so no full adjacency matrix is ever held. The per-table tickets, the
    global digest and the fold assignment are then rebuilt and must match the monolithic path
    byte-for-byte before any renal filtering.
    """
    from v8_renal.lanes import FoldLock

    order = list(tables)
    if not order or len({t['name'] for t in order}) != len(order):
        raise ValueError('the global lock needs uniquely named tables')
    for t in order:
        r, d, s = (np.asarray(t[k]) for k in ('recipient', 'donor', 'stratum'))
        if r.ndim != 1 or r.shape != d.shape or r.shape != s.shape:
            raise ValueError('global edges and strata are not row-aligned: ' + t['name'])
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    def factor(values):
        a = np.concatenate(values)
        if a.dtype.kind in 'iu':
            return pd.factorize(pd.Series(a).where(a > 0), sort=True)
        text = pd.Series(a, dtype='string').str.strip()
        return pd.factorize(text.mask(text.isin(['', '.', '0'])), sort=True)

    recipients, donors = [t['recipient'] for t in order], [t['donor'] for t in order]
    r, ru = factor(recipients)
    d, du = factor(donors)
    n_ru = len(ru)
    both = (r >= 0) & (d >= 0)
    uf = _DiskUnionFind(work/'union_parent.i64', n_ru + len(du))
    try:
        index = np.flatnonzero(both)
        for lo in range(0, len(index), chunk):
            block = index[lo:lo+chunk]
            for a, b in zip(r[block].tolist(), d[block].tolist()):
                uf.union(int(a), n_ru + int(b))
        labels = uf.labels(n_ru + len(du))
    finally:
        uf.close()
    # scipy.sparse.csgraph.connected_components labels component i as i in first-encounter order
    # over nodes 0..size-1; remap minimum-root labels to that order.
    root_of, vertex = {}, np.empty(n_ru + len(du), dtype='<i8')
    for node in range(n_ru + len(du)):
        root = int(labels[node])
        if root not in root_of:
            root_of[root] = len(root_of)
        vertex[node] = root_of[root]
    g = np.full(len(r), -1, dtype=np.int32)
    g[r >= 0] = vertex[r[r >= 0]]
    donor_only = (r < 0) & (d >= 0)
    g[donor_only] = vertex[d[donor_only] + n_ru]
    lengths = [len(t['recipient']) for t in order]
    stop = np.cumsum(lengths)[:-1]
    folds = _folds(g, order, seed, nfold)
    bound = {name: (gg, ff) for name, gg, ff in zip((t['name'] for t in order), np.split(g, stop),
                                                     np.split(folds, stop))}
    edges = {t['name']: (np.asarray(t['recipient']), np.asarray(t['donor'])) for t in order}
    digest = sha256()
    for name in bound:
        gg, ff = bound[name]
        p, dd = edges[name]
        digest.update(name.encode() + b'\0' + len(gg).to_bytes(8, 'little'))
        for values in (p, dd, gg, ff):
            a = np.asarray(values)
            if a.dtype.kind not in 'iu':
                raise ValueError('signed integer identifiers are required by the locked graph')
            digest.update(a.astype('<i8', copy=False).tobytes())
        gg.setflags(write=False)
        ff.setflags(write=False)
    lock = FoldLock(digest.hexdigest())
    if set(bound) == set((*RENAL_TRAIN, *AUXILIARY)) and (g >= 0).all():
        lock = lock.bind({n: {'group': gg, 'fold': ff} for n, (gg, ff) in bound.items()}, nfold)
    return lock, bound


def _folds(g, order, seed, nfold):
    from v6_pan_optn.contracts import assign_folds

    folds = np.full(len(g), -1, dtype='i1')
    keep = g >= 0
    strata = np.concatenate([np.asarray(t['stratum']) for t in order])
    folds[keep] = assign_folds(g[keep], strata[keep], seed, nfold)
    return folds


from v8_renal.lanes import AUXILIARY, RENAL_TRAIN  # noqa: E402  (kept last: no heavy imports)
