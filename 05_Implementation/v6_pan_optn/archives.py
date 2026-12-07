from contextlib import ExitStack, contextmanager
import csv
from hashlib import file_digest
import io
import os
from pathlib import Path
import zipfile

import pandas as pd


META = {'conversion_manifest.csv', 'missing_dat_files.csv'}


def sha256(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def private_dir(path, project):
    path, project = Path(path).resolve(), Path(project).resolve()
    sync = [Path(os.environ[k]).resolve() for k in ('OneDrive', 'OneDriveCommercial', 'OneDriveConsumer') if os.environ.get(k)]
    if (path.is_relative_to(project) or path == Path(path.anchor)
            or any(part.casefold().startswith('onedrive') for part in path.parts)
            or any(path.is_relative_to(folder) for folder in sync)):
        raise ValueError('work directory must be private and outside the project and OneDrive')
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == 'posix' and (path.stat().st_mode & 0o077):
        raise ValueError('work directory must not grant group or world permissions')
    return path


def member_name(name):
    return name.replace('\\', '/').rsplit('/', 1)[-1]


class StarExport:
    def __init__(self, paths):
        self.paths = tuple(Path(p).resolve(strict=True) for p in paths)
        if len(self.paths) != 4 or len(set(self.paths)) != 4:
            raise ValueError('supply four distinct OPTN archives')

    def __enter__(self):
        with ExitStack() as stack:
            self.members, self.parts = {}, []
            for path in self.paths:
                arc = stack.enter_context(zipfile.ZipFile(path, 'r'))
                count = 0
                for info in arc.infolist():
                    if info.is_dir():
                        continue
                    name = member_name(info.filename)
                    if not name.endswith('.csv') or name.casefold() in self.members:
                        raise ValueError('unexpected or duplicate STAR member name')
                    with arc.open(info) as raw:
                        bom = raw.peek(3).startswith(b'\xef\xbb\xbf')
                        with io.TextIOWrapper(raw, encoding='utf-8-sig', newline='') as text:
                            header = next(csv.reader(text, strict=True))
                    if len(header) != len(set(header)) or not all(header):
                        raise ValueError(f'invalid header in {name}')
                    self.members[name.casefold()] = (arc, info, tuple(header), bom)
                    count += 1
                self.parts.append({'name': path.name, 'sha256': sha256(path), 'files': count})
            self.stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self.stack.close()

    @contextmanager
    def open(self, name):
        archive, info, _, _ = self.members[name.casefold()]
        with archive.open(info) as raw:
            yield raw

    def header(self, name):
        return self.members[name.casefold()][2]

    def records(self, name):
        with self.open(name) as raw, io.TextIOWrapper(raw, encoding='utf-8-sig', newline='') as text:
            return list(csv.DictReader(text, strict=True))

    def frames(self, name, columns, chunksize):
        absent = set(columns) - set(self.header(name))
        if absent:
            raise ValueError(f'{name} missing columns: {sorted(absent)}')
        with self.open(name) as raw, pd.read_csv(raw, usecols=columns, dtype=str, encoding='utf-8-sig',
                                                 keep_default_na=False, chunksize=chunksize) as reader:
            yield from reader

    def inventory(self, recount):
        manifest = self.records('conversion_manifest.csv')
        names = [member_name(row['csv_file']) for row in manifest]
        expected = {n.casefold() for n in names} | META
        if (len(names) != len(set(n.casefold() for n in names)) or expected != set(self.members)
                or any(row['status'] != 'OK' for row in manifest)):
            raise ValueError('manifest is not a bijection onto the supplied STAR tables')
        tables = {}
        for name, row in sorted(zip(names, manifest)):
            manifest_rows, cols = int(row['rows']), int(row['columns'])
            if cols != len(self.header(name)):
                raise ValueError(f'{name} column count differs from manifest')
            actual = None
            if recount:
                actual = sum(len(x) for x in self.frames(name, [self.header(name)[0]], 50_000))
                if actual != manifest_rows:
                    raise ValueError(f'{name} row count {actual} differs from manifest {manifest_rows}')
            tables[name] = {'manifest_rows': manifest_rows, 'actual_rows': actual, 'columns': cols}
        return {'parts': self.parts, 'files': len(self.members), 'bom_files': sum(m[3] for m in self.members.values()),
                'tables': tables, 'manifest_rows': sum(t['manifest_rows'] for t in tables.values()),
                'actual_rows': sum(t['actual_rows'] for t in tables.values()) if recount else None,
                'absent_dat': sorted(member_name(r['expected_dat_file']) for r in self.records('missing_dat_files.csv'))}


def auxiliary_audit(path):
    needed = {'dataset_wise_data_dictionary.csv', 'data_quality_scorecard.csv',
              'living_donor_followup_timing.csv', 'kidney_flag1_capture_by_era.csv', 'date_sequence_review.json'}
    from json import load

    with zipfile.ZipFile(path, 'r') as arc:
        infos = [i for i in arc.infolist() if member_name(i.filename) in needed]
        if (len(infos) != len(needed) or set(member_name(i.filename) for i in infos) != needed
                or sum(i.file_size for i in infos) > 10_000_000):
            raise ValueError('auxiliary audit package has ambiguous or oversized evidence members')
        data = {}
        for info in infos:
            n = member_name(info.filename)
            with arc.open(info) as raw, io.TextIOWrapper(raw, encoding='utf-8-sig', newline='') as text:
                data[n] = load(text) if n.endswith('.json') else list(csv.DictReader(text, strict=True))
    scores = data['data_quality_scorecard.csv']
    return {'sha256': sha256(path), 'column_profiles': len(data['dataset_wise_data_dictionary.csv']),
            'all_missing_columns': {member_name(r['file']): int(r['all_missing_columns']) for r in scores
                                    if r['all_missing_columns'].isdigit()},
            'followup_timing': {r['FOL_CD']: {k: float(r[k]) for k in ('records', 'creat_observed', 'negative_creat_intervals')}
                                for r in data['living_donor_followup_timing.csv']},
            'capture_eras': {r['era']: {'eligible': int(r['baseline_donors']), 'observed': int(r['code10_creat'])}
                             for r in data['kidney_flag1_capture_by_era.csv']},
            'date_anomalies': {k: int(data['date_sequence_review.json'][k]) for k in
                               ('postop_test_before_donation', 'postop_test_year1900', 'postop_test_future_after_2026_11_01')}}
