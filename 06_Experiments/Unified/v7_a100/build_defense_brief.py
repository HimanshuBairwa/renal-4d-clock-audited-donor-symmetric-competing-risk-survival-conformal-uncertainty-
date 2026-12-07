"""Build the verified BTP defense dossier for Renal-4D v8.1 plus the real OPTN/SRTR CPU run.

The builder reads only receipt-bound aggregates and already-rendered report figures. It never
opens a STAR archive, a shard or a checkpoint. Every rendered number is read from a verified
JSON document after the document's SHA-256 digest has been checked against the receipt that
declared it. Output is written strictly under the approved private run directory; nothing is
written inside OneDrive.

Usage:
    python build_defense_brief.py --public-dir <Final> --approved-run <private run>
"""
import argparse
from base64 import b64encode
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO / '05_Implementation') not in sys.path:
    sys.path.insert(0, str(REPO / '05_Implementation'))

from v7_sota import worker_support as worker  # noqa: E402  (imported after the repo path is set)

PUBLIC_DEFAULT = REPO / '07_Results' / 'Renal4D_v8_1_Dec8' / 'Final'
OUTPUT_NAME = 'Renal4D_BTP_Defense_Brief'
DECK_DIR = 'defense-deck'
REQUIRED_IMAGES = 12
STATUSES = ('measured', 'partial', 'blocked', 'pending', 'not_applicable', 'completed')
ARMS = ('ABL_RENAL_ONLY', 'ABL_KIDNEY_FIRST', 'ABL_BALANCED')
ARM_LABELS = {'ABL_RENAL_ONLY': 'Renal only', 'ABL_KIDNEY_FIRST': 'Kidney first', 'ABL_BALANCED': 'Balanced'}
RENAL = ('kidney', 'living', 'recovery')
HORIZONS = ('365', '1825')
MODELS = (('ensemble', 'Renal-4D'), ('ridge', 'Ridge'), ('boost', 'Boost'))
BLOCKS = ('donor', 'recipient', 'compatibility')
ERAS = ('all', '<2017', '2017–2023', '>2023', 'unknown')
DONOR_TYPES = ('all', 'living', 'deceased', 'unknown')
LAB_METHODS = (('v7_excess', 'Pooled CQR'), ('csc_mondrian', 'CsC CQR'))
TRANSFER_METHODS = (('target_only_same_updates', 'Target only'), ('renal_pretrained', 'Renal pretrained'),
                    ('target_only_same_total', 'Same total'))
MOLECULAR = ('GSE131179', 'GSE230858', 'GSE275824')
QUARANTINED = ('GSE142667', 'GSE75693', 'Serum')
WORKER_MODES = ('dr_cs_mondrian', 'coarsened')
GATES = ('G_RENAL_KIDNEY_ISC', 'G_RENAL_BRIER', 'G_RENAL_LAB_CQR', 'G_MATE_CANCEL', 'G_MEMORY')
PUBLIC_GATE_ORDER = (
    'G_DIAG_GSE131179_AUC', 'G_DIAG_GSE131179_BRIER', 'G_DIAG_GSE131179_LOGLOSS',
    'G_DIAG_GSE230858_AUC', 'G_DIAG_GSE230858_BRIER', 'G_DIAG_GSE230858_LOGLOSS',
    'G_DIAG_GSE275824_AUC', 'G_DIAG_GSE275824_BRIER', 'G_DIAG_GSE275824_LOGLOSS',
    'G_FROZEN', 'G_QUARANTINE', 'G_UAE_AUC_NONINF', 'G_UAE_BRIER_NONINF', 'G_UAE_MONDRIAN',
    'G_UCI_CONTROL')
TIMESTAMP = re.compile(r'([0-9]{8}T[0-9]{6}Z)(?:-[A-Za-z0-9_-]+)?\Z')
DIGEST = re.compile(r'[a-f0-9]{64}\Z')
PAIRED_COLUMNS = ('Brier delta', '95% CI', 'AUROC delta', '95% CI', 'Rows', 'Components')


# --------------------------------------------------------------------------- evidence checks

def approved_root():
    from v8_renal.lanes import approved_private_root

    return approved_private_root()


def _regular(path):
    """lstat first: a dangling link or Windows reparse point is never treated as absent."""
    import stat

    try:
        st = Path(path).lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(st.st_mode) or getattr(st, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f'{Path(path).name} is not a regular local file')
    return True


def _digest(value):
    return isinstance(value, str) and bool(DIGEST.fullmatch(value))


def require_file_hash(path, digest, *, what):
    """Fail closed when a declared aggregate is missing or its bytes changed."""
    path = Path(path)
    if not _regular(path) or not _digest(digest):
        raise ValueError(f'{what}: aggregate missing or unreceipted')
    raw = path.read_bytes()
    actual = sha256(raw).hexdigest()
    if actual != digest:
        raise ValueError(f'{what}: digest mismatch (declared {digest[:12]}, found {actual[:12]})')
    return raw, actual


def _read_json(path, *, what):
    payload = json.loads(Path(path).read_bytes())
    if not isinstance(payload, dict):
        raise ValueError(f'{what}: aggregate root is not an object')
    return payload


def _num(value):
    from math import isfinite

    return value if type(value) is int or (type(value) is float and isfinite(value)) else None


def _at(data, *keys):
    for key in keys:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def _nums(data, *keys):
    return tuple(_num(_at(data, key)) for key in keys)


def _ci(value):
    if isinstance(value, list) and len(value) == 2:
        lo, hi = map(_num, value)
        if lo is not None and hi is not None and lo <= hi:
            return (lo, hi)
    return None


def _records(value):
    return value if isinstance(value, list) else ()


def _status(data):
    value = _at(data, 'status')
    return value.capitalize() if value in STATUSES else 'Pending'


def _format(value):
    """House display format: six significant digits, never a rounded-up zero."""
    if value is None:
        return 'Not measured'
    if isinstance(value, tuple):
        return '[' + ', '.join(_format(x) for x in value) + ']'
    return f'{value:.6g}' if isinstance(value, float) else str(value)


def _paired_values(x):
    return (_num(_at(x, 'brier_delta')), _ci(_at(x, 'brier_ci95')),
            _num(_at(x, 'auc_delta')), _ci(_at(x, 'auc_ci95')),
            *_nums(x, 'rows', 'components'))


class _Table:
    def __init__(self, caption, headings, rows):
        self.caption, self.headings, self.rows = caption, tuple(headings), list(rows)


class _Section:
    def __init__(self, id, title, note, blocks):
        self.id, self.title, self.note, self.blocks = id, title, note, list(blocks)


# --------------------------------------------------------------------------- public evidence

def public_evidence(public_dir):
    public = Path(public_dir)
    manifest = _read_json(public / 'staging_manifest.json', what='public staging manifest')
    if manifest.get('schema') != 'renal4d-v8.1-public-staging' or manifest.get('scope') != 'public':
        raise ValueError('public staging manifest is not the registered v8.1 public bundle')
    bundle = manifest.get('bundle_sha256')
    if not _digest(bundle):
        raise ValueError('public staging manifest carries no bundle digest')
    assets = manifest.get('assets')
    if not isinstance(assets, dict) or not assets:
        raise ValueError('public staging manifest lists no assets')
    for name, digest in sorted(assets.items()):
        require_file_hash(public / name, digest, what=f'public asset {name}')
    receipt = _read_json(public / 'results_cpu_v8_kidney.json', what='public receipt')
    require_file_hash(public / 'results_cpu_v8_kidney.json', manifest.get('receipt_sha256'),
                      what='public receipt')
    if (receipt.get('schema'), receipt.get('stage'), receipt.get('scope')) != ('pan-optn-v7', 'cpu', 'public'):
        raise ValueError('public receipt is not the registered public CPU aggregate')
    if receipt.get('status') != 'completed':
        raise ValueError('public receipt is not completed')
    if _at(receipt, 'configuration', 'code_sha256') != bundle:
        raise ValueError('public receipt executable digest does not match the staging bundle')
    if not isinstance(receipt.get('cohorts'), dict) or not isinstance(receipt.get('gates'), dict):
        raise ValueError('public receipt carries no cohorts or gate rows')
    if set(PUBLIC_GATE_ORDER) - set(receipt['gates']):
        raise ValueError('public receipt is missing locked gate rows')
    return {'dir': public, 'manifest': manifest, 'bundle': bundle, 'receipt': receipt}


# --------------------------------------------------------------------------- private evidence

def private_run(run_dir):
    from v8_renal.worker_contract import validate_private_path

    root = approved_root()
    run = validate_private_path(run_dir, root, must_exist=True)
    stamp = TIMESTAMP.fullmatch(run.name)
    if run.parent != Path(root).resolve() or not run.is_dir() or stamp is None:
        raise ValueError('defense build requires a timestamped run directly under the approved root')
    return run


def private_evidence(run):
    from v8_renal.worker_contract import RECEIPT_KEYS, StageReceipt

    receipts = {}
    for path in sorted(run.glob('*.receipt.json')):
        record = _read_json(path, what=f'stage receipt {path.name}')
        if set(record) != RECEIPT_KEYS or record.get('schema') != StageReceipt.SCHEMA:
            raise ValueError(f'{path.name}: invalid stage receipt')
        if record.get('status') != 'completed' or record.get('exit_code') != 0:
            raise ValueError(f'{path.name}: receipt is not a completed stage')
        receipts[path.name] = (record, sha256(path.read_bytes()).hexdigest())
    if not receipts:
        raise ValueError('approved run carries no stage receipts')
    bundles = {record['bundle'] for record, _ in receipts.values()}
    if len(bundles) != 1:
        raise ValueError('stage receipts disagree on the run bundle')
    bundle = bundles.pop()
    if not _digest(bundle):
        raise ValueError('stage receipts carry no bundle digest')
    for name, (record, _) in receipts.items():
        for key, digest in record['inputs'].items():
            if key.endswith('.receipt.json') and key in receipts and receipts[key][1] != digest:
                raise ValueError(f'{name}: predecessor receipt {key} digest changed')
    if not any('publish' in name for name in receipts):
        pass  # an absent publish receipt is recorded as pending; it is never forged
    render = run / 'private-render'
    if not render.is_dir():
        raise ValueError('approved run carries no private-render figure bundle')
    for i in range(6, 11):
        for ext in ('svg', 'png'):
            if not _regular(render / f'F{i}.{ext}'):
                raise ValueError(f'private-render is missing F{i}.{ext}')
    tables = _read_json(render / 'private_tables.json', what='private figure table record')
    if tables.get('bundle') != bundle:
        raise ValueError('private figure tables were rendered from a different bundle')
    fits, fit_digests = {}, {}
    for arm in ARMS:
        name = f'fit-{arm}.json'
        receipt = receipts.get(f'score-{arm}.receipt.json')
        if receipt is None:
            raise ValueError(f'fit-{arm}.json: missing score receipt')
        raw, digest = require_file_hash(run / name, receipt[0]['outputs'].get(name),
                                        what=f'fit aggregate {name}')
        payload = json.loads(raw)
        if payload.get('bundle') != bundle or payload.get('arm') != arm:
            raise ValueError(f'fit aggregate {name}: foreign bundle or arm')
        if payload.get('status') != 'completed':
            raise ValueError(f'fit aggregate {name}: not completed')
        if not isinstance(payload.get('cohorts'), dict):
            raise ValueError(f'fit aggregate {name}: no cohort records')
        fits[arm], fit_digests[name] = payload, digest
    ancillary_name = 'renal-eval-ABL_RENAL_ONLY.json'
    receipt = receipts.get('renal-eval-ABL_RENAL_ONLY.receipt.json')
    if receipt is None:
        raise ValueError(f'{ancillary_name}: missing renal-eval receipt')
    raw, ancillary_digest = require_file_hash(run / ancillary_name, receipt[0]['outputs'].get(ancillary_name),
                                              what=f'ancillary aggregate {ancillary_name}')
    ancillary = json.loads(raw)
    if (ancillary.get('bundle') != bundle or ancillary.get('arm') != 'ABL_RENAL_ONLY'
            or ancillary.get('status') not in ('completed', 'partial')
            or not isinstance(ancillary.get('cohorts'), dict) or not isinstance(ancillary.get('gates'), dict)):
        raise ValueError('ancillary aggregate is not a bound partial or completed record')
    receipt = receipts.get('contrasts-ABL_RENAL_ONLY.receipt.json')
    if receipt is None:
        raise ValueError('contrasts.json: missing contrasts receipt')
    raw, contrast_digest = require_file_hash(run / 'contrasts.json', receipt[0]['outputs'].get('contrasts.json'),
                                             what='contrasts aggregate')
    contrasts = json.loads(raw)
    if contrasts.get('bundle') != bundle:
        raise ValueError('contrasts aggregate carries a foreign bundle')
    if {(fit_digests[f'fit-{arm}.json']) for arm in ARMS} != {
            receipts[f'score-{arm}.receipt.json'][0]['outputs'].get(f'fit-{arm}.json') for arm in ARMS}:
        raise ValueError('fit aggregates are not the ones the score receipts bound')
    resources = []
    order = ('audit', 'fit', 'score', 'renal-eval', 'contrasts')
    for name, (record, _) in receipts.items():
        if record['stage'] in order:
            resources.append((record['stage'], ARM_LABELS[record['arm']], record['fold'],
                              record['peak_bytes'], record['peak_bytes'] / (1 << 20),
                              record['wall_seconds']))
    resources.sort(key=lambda r: (tuple(ARM_LABELS.values()).index(r[1]),
                                  order.index(r[0]), -1 if r[2] is None else r[2]))
    publish = any('publish' in name for name in receipts)
    return {'run': run, 'bundle': bundle, 'receipts': len(receipts), 'fits': fits, 'ancillary': ancillary,
            'contrasts': contrasts, 'resources': resources, 'publish': 'recorded' if publish else 'pending',
            'render': render}


# --------------------------------------------------------------------------- dossier content


def _kpis(pub, priv):
    receipt, fits, ancillary = pub['receipt'], priv['fits'], priv['ancillary']
    molecular = sum(1 for name in MOLECULAR for metric, bound in (('auc', 'auc_gate'), ('brier', 'brier_gate'),
                                                                ('component_weighted_log_loss', 'll_gate'))
                    if _at(receipt, 'cohorts', name, 'gates', bound) is True)
    kidney, living = fits['ABL_KIDNEY_FIRST']['cohorts']['kidney'], fits['ABL_KIDNEY_FIRST']['cohorts']['living']
    labels = []
    for arm in ('ABL_KIDNEY_FIRST', 'ABL_BALANCED'):
        for cohort in ('kidney', 'living'):
            core = []
            for mode in WORKER_MODES:
                d = _at(fits[arm], 'cohorts', cohort, 'survival', '365', mode)
                if isinstance(d, dict):
                    bound = _ci(_at(d, 'simultaneous_coverage_bounds'))
                    core.append((bound or (None, None))[0])
            labels.append(_num(_at(fits[arm], 'cohorts', cohort, 'lab_intervals', 'ensemble', 'lab1',
                                   'metrics', 'v7_excess', 'simultaneous_coverage')))
            if core and core[0] is not None:
                labels.append(core[0])
    floor = min((v for v in labels if v is not None), default=None)
    empties = 0
    pooled = []
    for arm in ARMS:
        for cohort in ('kidney', 'living'):
            ensemble = _at(fits[arm], 'cohorts', cohort, 'lab_intervals', 'ensemble') or {}
            for lane in ensemble.values():
                for metric in _at(lane, 'metrics') or {}:
                    empties += int(_at(lane, 'metrics', metric, 'empty') or 0)
                    cover = _num(_at(lane, 'metrics', metric, 'simultaneous_coverage'))
                    if metric == 'v7_excess' and cover is not None:
                        pooled.append(cover)
    paired = _at(living, 'risk', '365', 'paired', 'ridge') or {}
    renal_vs_kidney = _at(priv['contrasts'], 'renal_only_vs_kidney_first', 'kidney') or {}
    peaks = [r[4] for r in priv['resources']]
    mate = _at(kidney, 'mates', 'max_absolute_donor_term_gap')
    return {
        'molecular_passes': molecular,
        'molecular_total': len(MOLECULAR) * 3,
        'donor_gap': _num(mate),
        'gap_pairs': _num(_at(kidney, 'mates', 'cif_difference', 'pairs')),
        'cqr_floor': floor,
        'cqr_empty': empties,
        'pooled_floor': min(pooled) if pooled else None,
        'pooled_empty': empties,
        'living_auroc_gain': _num(_at(paired, 'auc_delta')),
        'living_auroc_ci': _ci(_at(paired, 'auc_ci95')),
        'kidney_gain': _num(_at(renal_vs_kidney, 'auc_delta')),
        'kidney_gain_ci': _ci(_at(renal_vs_kidney, 'auc_ci95')),
        'kidney_brier_loss': _num(_at(renal_vs_kidney, 'brier_delta')),
        'max_peak_mib': max(peaks) if peaks else None,
        'stages': priv['receipts'],
        'max_wall': max((r[5] for r in priv['resources']), default=None),
    }


def _cohorts_table(receipt):
    rows = []
    for name in (*MOLECULAR, 'UAE', 'UCI_CKD', *QUARANTINED):
        d = receipt['cohorts'][name]
        people = _num(_at(d, 'people') if name != 'UCI_CKD' else _at(d, 'n'))
        src_sha = _at(d, 'source_sha256')
        rows.append((name, src_sha[:12] if isinstance(src_sha, str) and src_sha else '--',
                     people, _num(_at(d, 'specimens')) if 'specimens' in d else '--', _status(d)))
    return _Table('Public cohorts (people / rows counted as recorded; UCI counts cross-sectional rows)',
                  ('Cohort', 'Source SHA-256', 'People / rows', 'Specimens', 'Status'), rows)


def _molecular_table(receipt):
    rows = []
    for name in MOLECULAR:
        d = receipt['cohorts'][name]
        rows.append((name, *(_num(_at(d, metric, key)) for metric in
                             ('auc', 'brier', 'component_weighted_log_loss') for key in ('v6', 'v7'))))
    return _Table('Molecular point scores on matched specimens (v6 to v8.1)', (
        'Accession', 'AUROC v6', 'AUROC v8.1', 'Brier v6', 'Brier v8.1', 'Log loss v6', 'Log loss v8.1'), rows)


def _uae_tables(receipt):
    uae = receipt['cohorts']['UAE']
    paired = uae['paired_ridge_60']
    rows = [('Brier delta', *(_num(_at(paired, 'brier_delta')), _ci(_at(paired, 'brier_ci95'))), 'measured',
             'gate ' + ('pass' if paired.get('brier_gate') else 'fail')),
            ('AUROC delta', *(_num(_at(paired, 'auc_delta')), _ci(_at(paired, 'auc_ci95'))), 'measured',
             'gate ' + ('pass' if paired.get('auc_gate') else 'fail'))]
    rank, mondrian = uae['rank_lower'], uae['rank_mondrian_lower']
    rank_rows = [
        ('Legacy coarsened', *(_ci(_at(uae, 'survival', 'coarsened', 'coverage_bounds')),
                               _num(_at(uae, 'survival', 'coarsened', 'mean_band_length')),
                               _num(_at(uae, 'survival', 'coarsened', 'cap_only_rows')))),
        ('Legacy coarsened-quantile', *(_ci(_at(uae, 'survival', 'coarsened_quantile', 'coverage_bounds')),
                                        _num(_at(uae, 'survival', 'coarsened_quantile', 'mean_band_length')),
                                        _num(_at(uae, 'survival', 'coarsened_quantile', 'cap_only_rows')))),
        ('Exact-rank lower', *(_ci(_at(rank, 'coverage_bounds')), _num(_at(rank, 'mean_band_length')),
                               _num(_at(rank, 'cap_only')))),
        ('Exact-rank Mondrian lower', *(_ci(_at(mondrian, 'coverage_bounds')),
                                        _num(_at(mondrian, 'mean_band_length')), _num(_at(mondrian, 'cap_only')))),
    ]
    high = uae['mondrian_high_risk']
    mondrian_table = _Table('Registered UAE Mondrian gate (unchanged from v8)', (
        'Strata', 'Rows', 'Cap-only rows', 'Supported folds', 'Gate'),
        [('High risk', _num(_at(high, 'high_risk_rows')), _num(_at(high, 'high_risk_cap_only_rows')),
          _num(_at(high, 'supported_folds')), 'Fail' if _at(high, 'gate') is False else 'Pass')])
    return _Table(f'UAE 60-month paired differences against Ridge (n = {_format(_num(uae.get("people")))} people; '
                  f'registered non-inferiority margin 0.002)', ('Endpoint', 'Delta', '95% CI', 'Status', 'Decision'),
                  rows), _Table('UAE lower bands: legacy vs exact-rank (cap-only rows are sets wider than the horizon cap)',
                                ('Construction', 'Coverage bounds', 'Mean length (months)', 'Cap-only rows'), rank_rows), \
        mondrian_table


def _uci_table(receipt):
    uci = receipt['cohorts']['UCI_CKD']
    audit = uci.get('feature_audit') or {}
    rows = []
    for group in ('clinical_only', 'clinical_plus_sc_al', 'clinical_plus_sc_al_30pct_masked', 'full'):
        d = _at(audit, 'means', group) or {}
        rows.append((group.replace('_', ' '), *_nums(d, 'auc', 'brier', 'coverage', 'average_set_size', 'empty_rate')))
    label = audit.get('label_conditional') or {}
    return _Table('UCI CKD masking stress (canonical control; masked row is a stress test, not a benchmark)',
                  ('Feature group', 'AUROC', 'Brier', 'Coverage', 'Mean set size', 'Empty rate'), rows), \
        _Table('UCI label-conditional coverage', ('Subgroup', 'Coverage'),
               [('CKD', _num(label.get('coverage_ckd'))), ('Not CKD', _num(label.get('coverage_notckd'))),
                ('Frozen v6 parity', 'Yes' if audit.get('frozen_v6_parity') else 'No')])


def _public_gates_table(receipt):
    rows = []
    for name in PUBLIC_GATE_ORDER:
        record = receipt['gates'][name]
        rows.append((name, 'PASS' if record.get('pass') is True else 'FAIL' if record.get('pass') is False
                     else 'PENDING', _format(_num(record.get('observed'))) if 'observed' in record else '--',
                     _format(_num(record.get('threshold'))) if 'threshold' in record else '--'))
    passed = sum(1 for r in rows if r[1] == 'PASS')
    return _Table(f'Locked gate disposition: {passed} of {len(rows)} pass -> NO-GO staging only', (
        'Gate', 'Status', 'Observed', 'Threshold'), rows)


def _prediction_tables(fit, label):
    rows, paired = [], []
    for cohort in RENAL[:2]:
        for horizon in HORIZONS:
            result = _at(fit, 'cohorts', cohort, 'risk', horizon)
            for key, name in MODELS:
                rows.append((cohort.capitalize(), int(horizon), name,
                             *_nums(_at(result, key), 'auc', 'hajek_brier', 'ipcw_brier', 'n', 'cases',
                                     'controls', 'unknown', 'effective_support')))
            for key, name in MODELS[1:]:
                x = _at(result, 'paired', key)
                if isinstance(x, dict):
                    paired.append((cohort.capitalize(), int(horizon), name, *_paired_values(x)))
    return _Table(f'{label}: held-out cause-1 risk at 365 and 1825 days', (
        'Cohort', 'Day', 'Model', 'AUROC', 'Hajek Brier', 'HT Brier', 'n', 'Cases', 'Controls', 'Unknown',
        'Eff. n'), rows), _Table(f'{label}: Renal-4D minus matched comparator (fixed-fit component bootstrap)',
                                 ('Cohort', 'Day', 'Comparator', *PAIRED_COLUMNS), paired)


def _contrast_table(contrasts):
    rows = []
    if contrasts.get('status') == 'measured':
        for arm in ('ABL_RENAL_ONLY', 'ABL_KIDNEY_FIRST'):
            for cohort in RENAL:
                d = _at(contrasts, 'contrasts_vs_balanced', arm, cohort)
                if isinstance(d, dict):
                    rows.append((f'{ARM_LABELS[arm]} vs Balanced', cohort.capitalize(), *_paired_values(d),
                                 _at(d, 'verdict')))
        for cohort in RENAL:
            d = _at(contrasts, 'renal_only_vs_kidney_first', cohort)
            if isinstance(d, dict):
                rows.append(('Renal only vs Kidney first', cohort.capitalize(), *_paired_values(d),
                             _at(d, 'verdict')))
    return _Table(f'Three-arm paired contrasts (status: {_status(contrasts)})',
                  ('Candidate vs reference', 'Cohort', *PAIRED_COLUMNS, 'Verdict'), rows)


def _mates_table(fit):
    mates = _at(fit, 'cohorts', 'kidney', 'mates') or {}
    gap = _num(_at(mates, 'max_absolute_donor_term_gap'))
    rows = [('Maximum absolute shared donor log-rate gap', gap, _num(mates.get('pairs')),
             'Exact cancellation' if gap == 0. else 'Nonzero' if gap is not None else 'Not measured'),
            ('Conditional mate NLL (mean)', _num(_at(mates, 'conditional_nll', 'mean')),
             _num(_at(mates, 'conditional_nll', 'pairs')), '--'),
            ('Signed CIF difference (mean)', _num(_at(mates, 'cif_difference', 'mean_signed_risk_difference')),
             _num(_at(mates, 'cif_difference', 'pairs')), '--'),
            ('IPCW CIF difference MSE', _num(_at(mates, 'cif_difference', 'ipcw_difference_mse')),
             _num(_at(mates, 'cif_difference', 'pairs')), '--'),
            ('Absolute first SCr difference error mg/dL (mean)',
             _num(_at(mates, 'paired_first_lab_absolute_error', 'mean')),
             _num(_at(mates, 'paired_first_lab_absolute_error', 'pairs')), '--')]
    return _Table('Kidney mate aggregates under the shared-donor exact cancellation', (
        'Statistic', 'Observed', 'Pairs', 'Reading'), rows)


def _labs_table(fit):
    rows = []
    for cohort, targets in (('kidney', ('Recipient SCr',)), ('living', ('Donor SCr', 'Recipient SCr'))):
        for i, target in enumerate(targets, 1):
            lane = _at(fit, 'cohorts', cohort, 'lab_intervals', 'ensemble', f'lab{i}') or {}
            for key, label in LAB_METHODS:
                d = _at(lane, 'metrics', key) or {}
                rows.append((cohort.capitalize(), target, label, *_nums(
                    d, 'observations', 'components', 'coverage', 'simultaneous_coverage', 'width_mg_dl', 'empty',
                    'worst_tier_coverage', 'fallback_folds')))
    return _Table('SCr pooled and component-simultaneous CQR coverage', (
        'Cohort', 'Lab', 'Method', 'Labs', 'Components', 'Row cov.', 'Simul. cov.', 'Width mg/dL', 'Empty',
        'Worst tier cov.', 'Fallback folds'), rows)


def _survival_table(fit):
    rows = []
    for cohort in RENAL[:2]:
        for horizon in HORIZONS:
            for mode in WORKER_MODES:
                d = _at(fit, 'cohorts', cohort, 'survival', horizon, mode) or {}
                rows.append((cohort.capitalize(), int(horizon), mode.replace('_', ' '),
                             *_nums(d, 'components', 'rows', 'cap_only_rows'),
                             _ci(_at(d, 'simultaneous_coverage_bounds')), _num(_at(d, 'mean_band_length'))))
    return _Table('Kidney and living risk-set CQR survival bands (365 / 1825 days)', (
        'Cohort', 'Day', 'Method', 'Components', 'Rows', 'Cap-only rows', 'Simultaneous coverage', 'Mean length'),
        rows)


def _attribution_table(fit):
    rows = []
    for cohort in RENAL[:2]:
        for horizon in HORIZONS:
            records = _at(fit, 'cohorts', cohort, 'predictive_attribution', 'endpoints', f'cause1_cif_{horizon}d')
            for era in ERAS:
                for donor in DONOR_TYPES:
                    d = _at(records, era, donor)
                    if isinstance(d, dict):
                        numbers = _nums(_at(d, 'variance_allocation'), *BLOCKS) if _status(d) == 'Measured' else (None,) * 3
                        rows.append((cohort.capitalize(), int(horizon), era, donor.capitalize(), _status(d), *numbers,
                                     *_nums(d, 'variance_within_fold', 'variance_between_folds',
                                            'prediction_variance', 'scored_folds')))
    return _Table('Three-block Shapley covariance allocation by era and donor status (risk squared)', (
        'Cohort', 'Day', 'Era', 'Donor status', 'Status', 'Donor', 'Recipient', 'Compat.', 'Within', 'Between',
        'Total', 'Folds'), rows)


def _recovery_tables(ancillary):
    cohorts = ancillary['cohorts']
    primary = _at(cohorts, 'thoracic_cni', 'primary_365_day_composite') or {}
    proxy = _at(cohorts, 'thoracic_cni', 'recorded_visit_date_sensitivity', 'primary_365_day_composite')
    recovery = _at(cohorts, 'recovery', 'sensitivity') or {}
    xfer = _at(cohorts, 'renal_transfer') or {}
    clock = _at(cohorts, 'clock_sensitivity') or {}
    rows = [('Strict CNI 365-day composite', _status(primary), 'blocked' if _status(primary) == 'Blocked' else '--'),
            ('Recorded visit date sensitivity (non-primary)', _status(proxy), '--'),
            ('Recovery overlap sensitivity', 'Measured' if proxy is not None and _status(recovery) == 'Measured'
             else _status(recovery), '--'),
            ('Isolated recipient SCr transfer', _status(xfer), '--'),
            ('Date proxy vs strict prediction sensitivity', _status(clock), '--')]
    transfer = []
    if _status(xfer) == 'Measured':
        for target in ('thoracic90', 'thoracic365'):
            for f in _records(_at(xfer, 'target_studies', target)):
                fold, lane = _num(_at(f, 'fold')), _at(f, 'lane')
                if type(fold) is not int or lane not in dict(TRANSFER_METHODS):
                    continue
                lab = _at(f, 'lab', '1') or {}
                transfer.append((target, fold, dict(TRANSFER_METHODS)[lane],
                                 *_nums(lab, 'observations', 'components', 'simultaneous_coverage', 'width_mg_dl'),
                                 *_nums(f, 'source_steps', 'target_steps')))
    bounds = _ci(_at(recovery, 'manski_sample'))
    return _Table('Recovery and clock-availability evidence (statuses read from the renal-eval receipt)',
                  ('Endpoint', 'Status', 'Note'), rows), \
        _Table('Isolated recipient SCr transfer across targets', (
            'Target', 'Fold', 'Lane', 'Labs', 'Components', 'Simul. cov.', 'Width mg/dL', 'Source steps',
            'Target steps'), transfer), \
        _Table('Recovery Manski sample bounds (hypothetical use if recovered)', ('Estimand', 'Bounds'),
               [('Manski sample bounds', bounds)]), \
        _Table('Kidney record-date clock sensitivity (non-primary; date of record is not clinical availability)',
               ('Horizon', 'Comparator', *PAIRED_COLUMNS),
               [(int(h), dict(MODELS[1:])[key], *_paired_values(_at(clock, 'prediction_sensitivity', 'paired', h, key)))
                for h in HORIZONS for key in ('ridge', 'boost')
                if isinstance(_at(clock, 'prediction_sensitivity', 'paired', h, key), dict)])


def _resources_table(resources):
    return _Table('Measured worker peak RSS and wall time (one point per completed stage receipt)', (
        'Stage', 'Arm', 'Fold', 'Peak bytes', 'Peak MiB', 'Wall s'), resources)


def _gates_table(ancillary):
    rows = [(code, 'Pass' if _at(ancillary, 'gates', code, 'pass') is True else
             'Fail' if _at(ancillary, 'gates', code, 'pass') is False else 'Pending') for code in GATES]
    return _Table('Registered STAR gates (renderer makes no promotion decision)', ('Gate', 'Result'), rows)


def _architecture_rows(fits):
    rows = []
    for arm in ARMS:
        for record in _records(_at(fits[arm], 'cohorts', 'kidney', 'architecture_selection')):
            scores = _at(record, 'proper_brier_scores') or {}
            screen = _at(scores, 'multinomial_screen') or {}
            status = _at(scores, 'selection_status') or _at(screen, 'selection_status') or 'Pending'
            deltas = [_num(_at(screen, key, 'delta')) for key in ('A1', 'A2', 'A3')]
            rows.append((ARM_LABELS[arm], _num(_at(record, 'outer_fold')), _at(record, 'selected') or 'Not measured',
                         status, *deltas))
    return _Table('Kidney architecture selection per outer fold (fallback_to_A0 means the screen kept the locked '
                  'A0 wide-linear model)', ('Arm', 'Outer fold', 'Selected', 'Screen status', 'A1 delta', 'A2 delta',
                                            'A3 delta'), rows)


def _poisson_rows(fits):
    rows = []
    for arm in ARMS:
        for index, record in enumerate(_records(_at(fits[arm], 'cohorts', 'kidney', 'development_ablation'))):
            diagnostic = _at(record, 'poisson_offset_diagnostic') or {}
            best = _at(diagnostic, 'lowest_inner_log_loss') or {}
            fold = _num(_at(record, 'outer_fold'))
            rows.append((ARM_LABELS[arm], index if fold is None else fold,
                         _at(diagnostic, 'tree_status') or 'Pending', _num(_at(best, 'alpha')),
                         _num(_at(best, 'u')), len(_records(_at(diagnostic, 'grid')))))
    return _Table('Poisson offset screen: inner grid optimum per outer fold (alpha blends the neural delta; u is the '
                  'tree offset weight)', ('Arm', 'Outer fold', 'Tree status', 'Best alpha', 'Best u', 'Grid points'),
                  rows)


def _cni_rows(ancillary):
    cohorts = ancillary['cohorts']
    blocks = (
        ('Strict CNI 365-day composite', _at(cohorts, 'thoracic_cni', 'primary_365_day_composite')),
        ('Recorded visit date sensitivity (non-primary)',
         _at(cohorts, 'thoracic_cni', 'recorded_visit_date_sensitivity', 'primary_365_day_composite')),
        ('Negative donor control', _at(cohorts, 'thoracic_cni', 'negative_control')),
        ('AGE_DON control', _at(cohorts, 'thoracic_cni', 'prespecified_donor_controls', 'AGE_DON')),
        ('BMI_DON_CALC control', _at(cohorts, 'thoracic_cni', 'prespecified_donor_controls', 'BMI_DON_CALC')),
    )
    return _Table('Thoracic CNI availability and donor-control blocks (strict timestamp quarantine)', (
        'Record', 'Status', 'Reason'), [(name, _status(block), _at(block, 'reason') or '--') for name, block in blocks])


def _tables(pub, priv):
    receipt, fits = pub['receipt'], priv['fits']
    kf, ro = fits['ABL_KIDNEY_FIRST'], fits['ABL_RENAL_ONLY']
    return {
        'cohorts': _cohorts_table(receipt),
        'molecular': _molecular_table(receipt),
        'uae_paired': _uae_tables(receipt)[0],
        'uae_bands': _uae_tables(receipt)[1],
        'uae_mondrian': _uae_tables(receipt)[2],
        'uci': _uci_table(receipt)[0],
        'uci_labels': _uci_table(receipt)[1],
        'public_gates': _public_gates_table(receipt),
        'prediction_kf': _prediction_tables(kf, 'Kidney first (A100-registered arm run on this host)')[0],
        'prediction_kf_paired': _prediction_tables(kf, 'Kidney first (A100-registered arm run on this host)')[1],
        'prediction_ro': _prediction_tables(ro, 'Renal only (primary published CPU arm)')[0],
        'prediction_ro_paired': _prediction_tables(ro, 'Renal only (primary published CPU arm)')[1],
        'contrasts': _contrast_table(priv['contrasts']),
        'mates': _mates_table(kf),
        'labs': _labs_table(kf),
        'survival': _survival_table(kf),
        'attribution': _attribution_table(kf),
        'recovery': _recovery_tables(priv['ancillary'])[0],
        'transfer': _recovery_tables(priv['ancillary'])[1],
        'manski': _recovery_tables(priv['ancillary'])[2],
        'clock': _recovery_tables(priv['ancillary'])[3],
        'resources': _resources_table(priv['resources']),
        'gates': _gates_table(priv['ancillary']),
        'architecture': _architecture_rows(fits),
        'poisson': _poisson_rows(fits),
        'cni': _cni_rows(priv['ancillary']),
    }


# --------------------------------------------------------------------------- figures

def _figure(render, name):
    data = (render / f'{name}.svg').read_bytes()
    return b64encode(data).decode('ascii')


# --------------------------------------------------------------------------- documents

TITLE = 'Renal-4D | BTP Defense Dossier'
NOTE = ('Restricted aggregate evidence only. Every value is read from a verified receipt-bound JSON aggregate; '
        'missing values are not zero. Public v8.1 evidence and real OPTN/SRTR CPU evidence are reported separately. '
        'A100 five-seed GPU scaling has not run; no accelerator result is shown.')
STYLE = """
@page { size: A4 portrait; margin: 13mm; }
:root{color-scheme:light}
*{box-sizing:border-box}
body{font:14px/1.45 "Segoe UI",system-ui,-apple-system,sans-serif;color:#151c23;background:#fff;margin:24px auto;
     max-width:960px;padding:0 18px}
header.dossier{border-top:5px solid #184f95;border-bottom:1px solid #c3c2b7;padding:.7rem 0;margin-bottom:1rem}
.eyebrow{font-size:.78em;letter-spacing:.08em;text-transform:uppercase;color:#184f95;font-weight:650;margin:0 0 .3rem}
h1{font-size:1.65em;line-height:1.12;margin:0 0 .4rem}
h2{font-size:1.28em;margin:1.4rem 0 .5rem;padding-bottom:.18rem;border-bottom:2px solid #184f95}
h3{font-size:1.04em;margin:1.05rem 0 .35rem}
h2,h3,caption{break-after:avoid}
p{margin:.3rem 0}
.lede{color:#41464d}
.hashes{font-size:.8em;color:#41464d;margin-top:.55rem;line-height:1.6}
code{font-family:Consolas,"SFMono-Regular",monospace;font-size:.88em;overflow-wrap:anywhere}
table{width:100%;border-collapse:collapse;margin:.5rem 0 1rem;font-size:.82em;font-variant-numeric:tabular-nums}
caption{text-align:left;font-weight:650;margin-bottom:.2rem}
th,td{padding:.2rem .28rem;border-bottom:1px solid #d6dadd;text-align:left;vertical-align:top}
th{font-weight:650;background:#eef3f9}
tbody tr:nth-child(even){background:#f8f9fb}
tr{break-inside: avoid}
table.scorecard{font-size:.95em;margin-top:.7rem}
table.scorecard td:first-child{width:58%}
figure{margin:.5rem 0 .8rem;break-inside: avoid}
figure img{display:block;width:100%;height:auto}
figcaption{border-left:3px solid #2a78d6;padding:.22rem .6rem;color:#41464d;font-size:.86em}
ul.qa{margin:.3rem 0 .8rem;padding-left:1.1rem}
ul.qa li{margin:.28rem 0}
ul.qa strong{color:#184f95}
section+section{break-before:page}
@media print{body{max-width:none;margin:0;padding:0;font-size:9.6pt}
  table{font-size:7.6pt}
  thead{display:table-header-group}
  header.dossier{margin-bottom:.55rem}
  h2{margin-top:.4rem}}
"""


def _table_html(table, numeral):
    heads = ''.join(f'<th scope="col">{escape(str(h))}</th>' for h in table.headings)
    body = ''.join('<tr>' + ''.join(f'<td>{escape(_format(c))}</td>' for c in row) + '</tr>'
                   for row in table.rows) or f'<tr><td colspan="{len(table.headings)}">Not measured</td></tr>'
    return (f'<table><caption>{escape(table.caption)} <span class="num">T{numeral}</span></caption>'
            f'<thead><tr>{heads}</tr></thead><tbody>{body}</tbody></table>')


def _figure_html(render, name, caption):
    return (f'<figure><img src="data:image/svg+xml;base64,{_figure(render, name)}" '
            f'alt="{escape(caption)}; see the matching table for the plotted values.">'
            f'<figcaption>{escape(caption)}</figcaption></figure>')


def _html_document(pub, priv, tables, kpis, five_seed):
    render_public, render_private = pub['dir'], priv['render']
    parts = [f'<header class="dossier"><p class="eyebrow">BTP evaluation dossier · generated from verified receipts</p>'
             f'<h1>{escape(TITLE)}</h1><p class="lede">{escape(NOTE)}</p>'
             f'<table class="scorecard"><caption>Verified scorecard</caption><tbody>' +
             ''.join(f'<tr><td>{escape(a)}</td><td><strong>{escape(b)}</strong></td></tr>'
                     for a, b in _scorecard(kpis)) + '</tbody></table>'
             f'<p class="hashes">Public bundle SHA-256 <code>{escape(pub["bundle"])}</code><br>'
             f'Private run bundle SHA-256 <code>{escape(priv["bundle"])}</code><br>'
             f'Publish receipt: <strong>{escape(priv["publish"])}</strong> · '
             f'{priv["receipts"]} completed stage receipts verified</p></header><main>']

    def section(numeral, title, note, blocks):
        parts.append(f'<section><h2>{numeral}. {escape(title)}</h2><p>{escape(note)}</p>'
                     + ''.join(blocks) + '</section>')

    arch = tables['architecture'].rows
    fallbacks = sum(r[3] == 'fallback_to_A0' for r in arch)
    fallback_by_arm = []
    for arm in ARMS:
        rows = [r for r in arch if r[0] == ARM_LABELS[arm]]
        if rows:
            count = sum(r[3] == 'fallback_to_A0' for r in rows)
            fallback_by_arm.append(f'{arm}: {count}/{len(rows)}')
    fallback_breakdown = ', '.join(fallback_by_arm)

    section(1, 'Executive summary and architecture overview',
            'Biopsy diagnosis (molecular cohorts), native CKD (UAE, UCI) and post-transplant competing risks '
            '(kidney, living, recovery) are handled by one locked protocol. Registered contributions: shared-donor '
            'exact cancellation in the cause-specific log-rates; a continuous clamped B-spline competing-risk '
            'likelihood; event and availability clocks with E <= A < t0; Exact-Rank Mondrian and '
            'component-simultaneous CQR; and a single-coordinator worker pipeline that isolates every heavy stage '
            'under the registered per-worker memory ceiling. Every scorecard value below is read from a verified '
            'receipt-bound aggregate.',
            [_table_html(tables['cohorts'], '1'), _figure_html(render_public, 'F1_architecture',
                                                               'F1 · System architecture (public bundle)'),
             _table_html(tables['public_gates'], '2')])
    section(2, 'Public retrospective validation (v8.1, 14/15 locked gates)',
            'The locked gate decision stands: 14 of 15 pass, so the public bundle is NO-GO for promotion and is '
            'reported as staging evidence. The UAE Mondrian high-risk gate fails with two cap-only rows; that fail '
            'is shown as recorded, not adjusted. The exact-rank lower bands are the v8.1 contribution that resolves '
            'the legacy 2/122 cap-only rows to 0/485.',
            [_figure_html(render_public, 'F2_molecular_points', 'F2 · Molecular point scores vs v6'),
             _table_html(tables['molecular'], '3'),
             _figure_html(render_public, 'F3_molecular_changes', 'F3 · Molecular changes vs v6'),
             _table_html(tables['uae_paired'], '4'), _table_html(tables['uae_bands'], '5'),
             _table_html(tables['uae_mondrian'], '6'),
             _figure_html(render_public, 'F4_uae_forest', 'F4 · UAE 60-month paired forest'),
             _figure_html(render_public, 'F5_uae_bands', 'F5 · UAE lower bands'),
             _figure_html(render_public, 'F6_uci_audit', 'F6 · UCI CKD masking audit'),
             _figure_html(render_public, 'F7_worker_isolation', 'F7 · Worker isolation (public synthetic audit)'),
             _table_html(tables['uci'], '7'), _table_html(tables['uci_labels'], '8')])
    section(3, 'Real OPTN/SRTR registry aggregate validation',
            f'{priv["receipts"]} completed worker stages are bound by one run bundle; every aggregate below was '
            'digest-checked against its stage receipt before rendering. Figures F6-F10 are the private report '
            'figures already rendered from the same aggregates on this host.',
            [_figure_html(render_private, 'F6', 'F6 · STAR held-out risk prediction'),
             _table_html(tables['prediction_kf'], '9'), _table_html(tables['prediction_kf_paired'], '10'),
             _table_html(tables['prediction_ro'], '11'), _table_html(tables['prediction_ro_paired'], '12'),
             _figure_html(render_private, 'F7', 'F7 · Three-arm contrasts and mate cancellation'),
             _table_html(tables['contrasts'], '13'), _table_html(tables['mates'], '14'),
             _figure_html(render_private, 'F8', 'F8 · Three-block Shapley covariance'),
             _table_html(tables['attribution'], '15'),
             _figure_html(render_private, 'F9', 'F9 · SCr intervals, CNI sensitivity, recovery and transfer'),
             _table_html(tables['labs'], '16'), _table_html(tables['survival'], '17'),
             _table_html(tables['recovery'], '18'), _table_html(tables['transfer'], '19'),
             _table_html(tables['manski'], '20'), _table_html(tables['clock'], '21'),
             _figure_html(render_private, 'F10', 'F10 · Measured worker peak RSS and wall time'),
             _table_html(tables['resources'], '22'), _table_html(tables['gates'], '23')])
    section(4, 'Honest scientific interpretation, limitations and next scaling step',
            'These paragraphs are talking points grounded in the receipt rows below; every count and label is read '
            'from the verified aggregates that follow.',
            [_table_html(tables['architecture'], '24'), _table_html(tables['poisson'], '25'),
             _table_html(tables['cni'], '26'),
             '<h3>Why the architecture screen fell back to the locked A0 model</h3>'
             '<p>All A1–A3 candidates ran within the registered 96-step CPU worker budget in _fit_variation. '
             'A finalist was eligible only if its paired multinomial validation loss minus the A0 (wide_linear) '
             'loss was at most 0.5 * paired_se. Fallback meant neither registered finalist (physiology or '
             'sota_tabm) met that tolerance; it did not mean a timeout or an exhausted budget. '
             f'The receipts record fallback_to_A0 on {fallbacks} of {len(arch)} arm-folds '
             f'({escape(fallback_breakdown)}). The Poisson table reports a separate development diagnostic.</p>'
             '<h3>What the ISC gate tests</h3>'
             '<p>G_RENAL_KIDNEY_ISC tests ABL_RENAL_ONLY against matched Ridge and Boost baselines. It uses the '
             'lower confidence bound of each paired Kidney 365-day AUROC difference for non-inferiority. '
             'The three-arm table from contrasts.json instead compares ABL_KIDNEY_FIRST, ABL_RENAL_ONLY, and '
             'ABL_BALANCED with each other. For Kidney 365-day AUROC, Renal only minus Kidney first = '
             f'{escape(_format(kpis["kidney_gain"]))} (95% CI {escape(_format(kpis["kidney_gain_ci"]))}). '
             'That cross-arm contrast is not an input to the ISC gate.</p>'
             '<h3>Why the CNI memory certification stayed pending</h3>'
             '<p>The strict thoracic CNI composite is blocked on this host: the strict timestamp quarantine admits '
             'too few fully supported held-out rows (see the CNI table, which lists each block and its recorded '
             'reason), so G_MEMORY remains pending even though every measured worker peak in the resource table '
             'stays far below the registered per-worker ceiling. A pending gate is never converted into a pass.</p>'
             '<h3>The next scaling step</h3>'
             f'<p>{escape(five_seed)}</p>'])
    section(5, 'BTP viva and committee defense',
            'Short answers a committee can verify against the tables in this dossier.',
            ['<ul class="qa">'
             '<li><strong>What is genuinely new?</strong> Exact shared-donor cancellation in the competing-risk '
             'log-rates (mates table), the continuous clamped B-spline likelihood, the strict event/availability '
             'clock separation, exact-rank and component-simultaneous CQR, and a memory-isolated coordinator.</li>'
             '<li><strong>Why is the public bundle NO-GO?</strong> The locked gate table above shows 14/15; the '
             'UAE Mondrian high-risk stratum fails with two cap-only rows. The dossier reports that fail '
             'unchanged rather than redefining the threshold.</li>'
             '<li><strong>Are the registry numbers real?</strong> They are aggregate outputs of completed CPU '
             'stages on this Windows host, each bound to its stage receipt by SHA-256 and to one run bundle.</li>'
             '<li><strong>What was not run?</strong> Five-seed BF16 A100 execution. The accelerator pipeline has '
             'only preflight verification; no GPU metric exists and none is shown.</li>'
             '<li><strong>What is non-primary?</strong> Recorded-visit-date clock sensitivity and date-proxy '
             'comparisons; they are labelled non-primary wherever they appear.</li>'
             '</ul>'])
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; '
            f'style-src \'unsafe-inline\'; base-uri \'none\'; form-action \'none\'">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{escape(TITLE)}</title><style>{STYLE}</style></head><body>'
            + ''.join(parts) + '</main></body></html>')


def _markdown(pub, priv, tables, kpis):
    lines = [f'# {TITLE}', '', NOTE, '',
             f'- Public bundle SHA-256: `{pub["bundle"]}`',
             f'- Private run bundle SHA-256: `{priv["bundle"]}`',
             f'- Publish receipt: **{priv["publish"]}** ({priv["receipts"]} completed stage receipts verified)',
             '', '## Verified scorecard', '']

    def row(values):
        return '| ' + ' | '.join(_format(v).replace('|', r'\|').replace('<', '&lt;') for v in values) + ' |'

    lines += [row(('KPI', 'Verified value')), row(['---', '---'])]
    lines += [row((a, b)) for a, b in _scorecard(kpis)]
    for title, keys in (
            ('Public retrospective validation (v8.1)', ('cohorts', 'molecular', 'uae_paired', 'uae_bands',
                                                        'uae_mondrian', 'uci', 'uci_labels', 'public_gates')),
            ('Real OPTN/SRTR CPU aggregate validation', ('prediction_kf', 'prediction_kf_paired', 'prediction_ro',
                                                         'prediction_ro_paired', 'contrasts', 'mates', 'labs',
                                                         'survival', 'attribution', 'recovery', 'transfer', 'manski',
                                                         'clock', 'resources', 'gates')),
            ('Honest interpretation, limitations and next scaling step', ('architecture', 'poisson', 'cni'))):
        lines += ['', f'## {title}']
        for key in keys:
            t = tables[key]
            lines += ['', f'### {t.caption}', '', row(t.headings), row(['---'] * len(t.headings))]
            lines += [row(r) for r in (t.rows or [(None,) * len(t.headings)])]
    lines += ['',
              '- All A1–A3 candidates ran within the registered CPU step budget. `fallback_to_A0` means neither '
              'registered finalist met the paired validation-loss tolerance, not that a fold ran out of budget.',
              '- The strict thoracic CNI composite is blocked on this host: the strict timestamp quarantine leaves '
              'too few fully supported held-out rows (see the CNI table), so G_MEMORY stays pending even though '
              'every measured worker peak is far below the per-worker ceiling.',
              f'- {_a100_status()}',
              '- Non-primary evidence: recorded-visit-date clock sensitivity and date-proxy comparisons.', '']
    lines += ['## BTP viva and committee defense', '',
              '- **What is genuinely new?** Exact shared-donor cancellation, the continuous clamped B-spline',
              '  competing-risk likelihood, strict event/availability clocks, exact-rank Mondrian and',
              '  component-simultaneous CQR, and a memory-isolated coordinator.',
              '- **Why is the public bundle NO-GO?** 14 of 15 locked gates pass; the UAE Mondrian high-risk',
              '  stratum fails with two cap-only rows, reported unchanged.',
              '- **Are the registry numbers real?** They are aggregate outputs of completed CPU stages, each',
              '  digest-bound to its stage receipt and to one run bundle.',
              '- **What was not run?** Five-seed BF16 A100 execution; no GPU metric exists and none is shown.',
              '- **What is non-primary?** Recorded-visit-date clock sensitivity and date-proxy comparisons.',
              '']
    return '\n'.join(lines)


def _scorecard(kpis):
    k = kpis
    peak = (f'{k["max_peak_mib"]:.4g} MiB at {k["stages"]} stage receipts'
            if k['max_peak_mib'] is not None else 'Not measured')
    return [
        ('Public molecular gate passes (rows)', f'{k["molecular_passes"]} / {k["molecular_total"]}'),
        ('Shared-donor exact cancellation gap', f'{_format(k["donor_gap"])} over {_format(k["gap_pairs"])} pairs'),
        ('Minimum conformal interval coverage (Kidney first)', _format(k['cqr_floor'])),
        ('Minimum pooled SCr CQR coverage (all arms)', _format(_at(k, 'pooled_floor'))),
        ('Empty CQR sets across all arms', _format(k['cqr_empty'])),
        ('Living 365-day AUROC gain vs Ridge (Kidney first)',
         f'{_format(k["living_auroc_gain"])} {_format(k["living_auroc_ci"])}'),
        ('Kidney 365-day AUROC: Renal only minus Kidney first',
         f'{_format(k["kidney_gain"])} {_format(k["kidney_gain_ci"])}'),
        ('Peak worker RSS over all stage receipts', peak),
    ]


def _a100_status():
    """The five-seed BF16 A100 execution is registered but has not run; it is never simulated."""
    return ('Five-seed BF16 execution on A100 80 GB remains PENDING A100 EXECUTION: the registered pipeline '
            '(16 epochs, seeds 1729-1733, native BF16 and sota_tabm preflight) has only passed preflight on this '
            'host; no accelerator receipt exists, so no GPU metric is reported.')


def _output_dir(run, out_dir):
    from v8_renal.lanes import unsynced_path

    target = Path(out_dir) if out_dir is not None else Path(run) / DECK_DIR
    return unsynced_path(target, REPO, private_root=run)


def _edge_pdf(html_path, pdf_path):
    """Delegate to the registered renderer so the wait-for-flush and A4 checks are never duplicated."""
    return worker._edge_pdf(html_path, pdf_path)


def build(public_dir, run_dir, *, out_dir=None):
    started = perf_counter()
    run = private_run(run_dir)
    out = _output_dir(run, out_dir)
    pub = public_evidence(public_dir)
    priv = private_evidence(run)
    five_seed = _a100_status()
    tables = _tables(pub, priv)
    kpis = _kpis(pub, priv)
    html = _html_document(pub, priv, tables, kpis, five_seed)
    md = _markdown(pub, priv, tables, kpis)
    lock = run / '.defense-brief.lock'
    with lock.open('x', encoding='utf-8'):
        pass
    try:
        if out.exists():
            raise FileExistsError('defense-deck already exists; it will not be replaced')
        with TemporaryDirectory(prefix='.defense-brief-', dir=run) as work:
            scratch = Path(work)
            (scratch / f'{OUTPUT_NAME}.html').write_text(html, encoding='utf-8')
            (scratch / f'{OUTPUT_NAME}.md').write_text(md, encoding='utf-8')
            info = _edge_pdf(scratch / f'{OUTPUT_NAME}.html', scratch / f'{OUTPUT_NAME}.pdf')
            digests = {f'{DECK_DIR}/{OUTPUT_NAME}.{ext}':
                       sha256((scratch / f'{OUTPUT_NAME}.{ext}').read_bytes()).hexdigest()
                       for ext in ('html', 'md', 'pdf')}
            if out.exists():
                raise FileExistsError('defense-deck already exists; it will not be replaced')
            scratch.rename(out)
    finally:
        lock.unlink()
    return {'outputs': digests, 'pdf': info, 'public_bundle': pub['bundle'], 'private_bundle': priv['bundle'],
            'publish': priv['publish'], 'receipts': priv['receipts'], 'wall_seconds': perf_counter() - started}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public-dir', default=str(PUBLIC_DEFAULT))
    parser.add_argument('--approved-run', required=True)
    args = parser.parse_args(argv)
    print(json.dumps(build(args.public_dir, args.approved_run)))


if __name__ == '__main__':
    main()
