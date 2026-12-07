"""Typed, immutable-array handoff for the private STAR worker stages."""
from dataclasses import fields as dataclass_fields
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np

from v8_renal.worker_contract import sha_file, validate_private_path


SCHEMA = 'renal4d-stage-shard-v1'
_RECORDS = {'CQR', 'CscBands'}


def study_shard_path(work, lane, name):
    if any(not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*', k) for k in (lane, name)):
        raise ValueError('invalid shard lane or name')
    work = Path(work)
    return validate_private_path(work/'shards'/lane/name/'manifest.json', work)


def write_study_shard(work, lane, name, study):
    """Create one manifest last, so interrupted writes cannot be mistaken for a shard."""
    manifest = study_shard_path(work, lane, name)
    manifest.parent.mkdir(parents=True)
    files = []

    def pack(obj):
        if isinstance(obj, np.ndarray):
            if obj.dtype.hasobject:
                raise TypeError('object arrays cannot cross a stage boundary')
            filename = f'{len(files):06d}.npy'
            path = manifest.parent/filename
            with path.open('xb') as stream:
                np.save(stream, np.ascontiguousarray(obj) if obj.ndim else obj, allow_pickle=False)
            files.append(sha_file(path))
            return ['array', len(files)-1]
        if isinstance(obj, dict):
            return ['dict', [[pack(k), pack(v)] for k, v in obj.items()]]
        if isinstance(obj, (tuple, list)):
            return ['tuple' if isinstance(obj, tuple) else 'list', [pack(v) for v in obj]]
        if isinstance(obj, np.generic):
            if obj.dtype.kind not in 'biufcSUmM':
                raise TypeError('unregistered NumPy scalar dtype in shard')
            return ['typed_scalar', [obj.dtype.str, obj.tobytes().hex()]]
        if isinstance(obj, float) and not math.isfinite(obj):
            return ['special', str(obj)]
        if obj is None or isinstance(obj, (str, bool, float, int)):
            return ['scalar', obj]
        if type(obj).__name__ in _RECORDS:
            return ['record', pack({f.name: getattr(obj, f.name) for f in dataclass_fields(obj)})]
        raise TypeError(f'unregistered shard value: {type(obj).__name__}')

    payload = pack(study)
    with manifest.open('x', encoding='utf-8') as out:
        json.dump({'schema': SCHEMA, 'lane': lane, 'name': name, 'arrays': files, 'data': payload}, out,
                  allow_nan=False, separators=(',', ':'))
    return manifest


def read_study_shard(work, lane, name, *, digest=None, fields=None):
    """Map only requested fields; hashing a field is part of accessing that field."""
    manifest = study_shard_path(work, lane, name)
    if digest is not None and sha_file(manifest) != digest:
        raise ValueError('shard manifest digest mismatch')
    doc = json.loads(manifest.read_text(encoding='utf-8'))
    if (doc['schema'], doc['lane'], doc['name']) != (SCHEMA, lane, name):
        raise ValueError('shard identity changed')
    files = doc['arrays']

    def unpack(node, select=None):
        tag, data = node
        if tag == 'array':
            if type(data) is not int or not 0 <= data < len(files):
                raise ValueError('unregistered shard array number')
            path = validate_private_path(manifest.parent/f'{data:06d}.npy', work, must_exist=True)
            if sha_file(path) != files[data]:
                raise ValueError('shard array digest mismatch')
            value = np.load(path, mmap_mode='r', allow_pickle=False)
            if not value.flags.c_contiguous or value.flags.writeable:
                raise ValueError('expected a contiguous read-only shard')
            return value
        if tag == 'dict':
            out = {}
            for k, v in data:
                key = unpack(k)
                if select is None or key in select:
                    if key in out:
                        raise ValueError('duplicate shard field')
                    out[key] = unpack(v)
            if select is not None and out.keys() != select:
                raise ValueError('requested shard fields are not all present')
            return out
        if select is not None:
            raise ValueError('field filtering requires a mapping shard')
        if tag in ('tuple', 'list'):
            return (tuple if tag == 'tuple' else list)(unpack(v) for v in data)
        if tag == 'record':
            return SimpleNamespace(**unpack(data))
        if tag == 'typed_scalar':
            dtype, raw = np.dtype(data[0]), bytes.fromhex(data[1])
            if dtype.kind not in 'biufcSUmM' or len(raw) != dtype.itemsize:
                raise ValueError('invalid numeric scalar in shard')
            return np.frombuffer(raw, dtype=dtype, count=1)[0]
        if tag == 'special' and data in ('nan', 'inf', '-inf'):
            return float(data)
        if tag == 'scalar' and (data is None or isinstance(data, (str, bool, float, int))):
            return data
        raise ValueError('unrecognized typed shard element')

    return unpack(doc['data'], None if fields is None else set(fields))
