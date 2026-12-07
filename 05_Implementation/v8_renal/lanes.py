from dataclasses import dataclass, replace
from hashlib import sha256
import os
from pathlib import Path
import stat

import numpy as np

from v6_pan_optn.contracts import assign_folds, components


RENAL_TRAIN = ('kidney', 'living', 'recovery')
AUXILIARY = ('thoracic90', 'thoracic365', 'liver')
RENAL_EVAL = ('thoracic_cni', 'renal_transfer')
KIDNEY_PUBLIC = ('GSE131179', 'GSE230858', 'GSE275824', 'UAE', 'UCI_CKD')
BLOCKED_PUBLIC = ('GSE142667', 'GSE75693', 'Serum')
APPENDIX = ('Gut', 'Oral', 'Yozgat_phase', 'Yozgat_week')


def approved_private_root():
    if os.name=='nt':
        return Path.home()/'pan_optn_private_work'/'v7-sota'
    return Path(os.environ.get('PAN_OPTN_WORK',Path.home()/'pan_optn_private_work'))/'v7-sota'


def require_primary_families(names):
    if not set(names) <= set(RENAL_TRAIN):
        raise ValueError('non-renal family is not allowed in primary training or selection')


def unsynced_path(path, project, *, private_root=None, must_exist=False):
    """Check both lexical and resolved paths; resolving first hides reparse points."""
    raw = Path(path)
    parts = raw.parts[1:] if raw.anchor else raw.parts
    if ('..' in parts or (os.name == 'nt' and (raw.drive.startswith('\\\\') or (raw.drive and not raw.is_absolute())
                                                or any(':' in x for x in parts)))):
        raise ValueError('registered storage requires a local path without traversal or streams')
    path = raw.absolute()
    project = Path(project).resolve()
    sync_roots = [Path(os.environ[key]).resolve() for key in ('OneDrive', 'OneDriveConsumer', 'OneDriveCommercial')
                  if os.environ.get(key)]

    def check(p):
        if (p == Path(p.anchor) or p.is_relative_to(project) or any('onedrive' in x.casefold() for x in p.parts)
                or any(p.is_relative_to(q) for q in sync_roots)):
            raise ValueError('registered storage must stay outside the project and OneDrive')

    check(path)
    for part in (path, *path.parents):
        try:
            st = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode) or getattr(st, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError('registered storage must not traverse a link or junction')
    resolved = path.resolve(strict=must_exist)
    check(resolved)
    if private_root is not None:
        parent = unsynced_path(private_root, project)
        if resolved == parent or not resolved.is_relative_to(parent):
            raise ValueError('restricted output must remain under its approved private root')
    return resolved


@dataclass(frozen=True)
class FoldLock:
    global_graph_sha256: str
    family_fold_sha256: str | None = None

    @classmethod
    def from_edges(cls, edges, strata, seed, nfold):
        if not edges or set(strata) != set(edges):
            raise ValueError('global edges and strata must agree before any lane is selected')
        people, donors = (np.concatenate([np.asarray(e[j]) for e in edges.values()]) for j in (0, 1))
        for name, (p, d) in edges.items():
            if np.shape(p) != np.shape(d) or np.shape(p) != np.shape(strata[name]):
                raise ValueError('global edges and strata are not row-aligned')
        graph = components(people, donors)
        folds = np.full(len(graph), -1, dtype='i1')
        keep = graph >= 0
        folds[keep] = assign_folds(graph[keep], np.concatenate([strata[n] for n in edges])[keep], seed, nfold)
        stop = np.cumsum([len(p) for p, _ in edges.values()])[:-1]
        tickets = dict(zip(edges, zip(np.split(graph, stop), np.split(folds, stop))))
        digest = sha256()
        for name, (g, f) in tickets.items():
            p, d = edges[name]
            digest.update(name.encode() + b'\0' + len(g).to_bytes(8, 'little'))
            for values in (p, d, g, f):
                a = np.asarray(values)
                if a.dtype.kind not in 'iu':
                    raise ValueError('signed integer identifiers are required by the locked graph')
                digest.update(a.astype('<i8', copy=False).tobytes())
            g.setflags(write=False)
            f.setflags(write=False)
        lock = cls(digest.hexdigest())
        if set(tickets) == set((*RENAL_TRAIN, *AUXILIARY)) and keep.all():
            lock = lock.bind({n: {'group': g, 'fold': f} for n, (g, f) in tickets.items()}, nfold)
        return lock, tickets

    def bind(self, studies, nfold):
        from v7_sota.clocks import fold_lock

        if set(studies) != set((*RENAL_TRAIN, *AUXILIARY)):
            raise ValueError('all six linked families must be validated before filtering a lane')
        digest = fold_lock(studies, nfold)
        if self.family_fold_sha256 is not None and self.family_fold_sha256 != digest:
            raise ValueError('family tickets changed after the global fold lock')
        return replace(self, family_fold_sha256=digest)

    def verify(self, studies, nfold):
        if self.family_fold_sha256 is None:
            raise ValueError('no verified family ticket map on the global fold lock')
        self.bind(studies, nfold)
        return True
