"""Private v8.1 renderer: read receipt-bound aggregates, never scores, checkpoints or patient rows."""
from base64 import b64encode
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from html import escape
import json
from math import isfinite
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, sleep

RENAL = ('kidney', 'living', 'recovery')
ANCILLARY = ('thoracic_cni', 'renal_transfer')
HORIZONS = ('365', '1825')
MODELS = (('ensemble', 'Renal-4D'), ('ridge', 'Ridge'), ('boost', 'Boost'))
BLOCKS = ('donor', 'recipient', 'compatibility')
ERAS = ('all', '<2017', '2017–2023', '>2023', 'unknown')
DONOR_TYPES = ('all', 'living', 'deceased', 'unknown')
LAB_METHODS = (('v7_excess', 'Pooled CQR'), ('csc_mondrian', 'CsC CQR'))
TRANSFER_METHODS = (('target_only_same_updates', 'Target only'),
                    ('renal_pretrained', 'Renal pretrained'), ('target_only_same_total', 'Same total'))
ARM_LABELS = {'ABL_RENAL_ONLY': 'Renal only', 'ABL_KIDNEY_FIRST': 'Kidney first', 'ABL_BALANCED': 'Balanced'}
STATUSES = ('measured', 'partial', 'blocked', 'pending', 'not_applicable', 'completed')
GATES = ('G_RENAL_KIDNEY_ISC', 'G_RENAL_BRIER', 'G_RENAL_LAB_CQR', 'G_MATE_CANCEL', 'G_MEMORY')
TIMESTAMP = re.compile(r'([0-9]{8}T[0-9]{6}Z)(?:-[A-Za-z0-9_-]+)?\Z')
DIGEST = re.compile(r'[a-f0-9]{64}\Z')
RESOURCE_RECEIPT = re.compile(r'(audit|fit|score|renal-eval|contrasts)-(ABL_[A-Z_]+)(?:-f(0|[1-9][0-9]*))?\.receipt\.json\Z')


def verify_fit_outputs(payload, arm):
    if not isinstance(payload, dict) or payload.get('arm') != arm:
        raise ValueError('fit aggregate does not belong to this arm')
    cohorts = payload.get('cohorts')
    if not isinstance(cohorts, dict) or not cohorts:
        raise ValueError('fit aggregate carries no cohort records')
    for record in cohorts.values():
        if not isinstance(record, dict) or record.get('status') not in ('measured', 'blocked', 'partial'):
            raise ValueError('fit aggregate record is not a typed stage result')
    if payload.get('status') not in ('completed', 'partial'):
        raise ValueError('fit aggregate has no completed stage status')
    return True


def _approved_run(run_dir):
    from v8_renal.lanes import approved_private_root
    from v8_renal.worker_contract import validate_private_path

    root = approved_private_root()
    run = validate_private_path(run_dir, root, must_exist=True)
    stamp = TIMESTAMP.fullmatch(run.name)
    if run.parent != root.resolve() or not run.is_dir() or stamp is None:
        raise ValueError('private render requires a timestamped run directly under the approved root')
    try:
        datetime.strptime(stamp[1], '%Y%m%dT%H%M%SZ')
    except ValueError as exc:
        raise ValueError('private run has an invalid UTC timestamp') from exc
    return run


def _regular_file(path):
    """Use lstat so a dangling link or Windows reparse point is not treated as absent."""
    try:
        st = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(st.st_mode) or getattr(st, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError('private aggregate or receipt is not a regular local file')
    return True


def _digest(value):
    return isinstance(value, str) and bool(DIGEST.fullmatch(value))


def _num(value):
    return value if type(value) is int or (type(value) is float and isfinite(value)) else None


def _read_receipt(path, stage, arm, fold, bundle=None):
    from v8_renal.worker_contract import RECEIPT_KEYS, StageReceipt

    raw = path.read_bytes()
    data = json.loads(raw)
    if (not isinstance(data, dict) or set(data) != RECEIPT_KEYS
            or data['schema'] != StageReceipt.SCHEMA or data['stage'] != stage or data['arm'] != arm
            or type(data['fold']) is not type(fold) or data['fold'] != fold
            or not _digest(data['bundle']) or (bundle is not None and data['bundle'] != bundle)
            or data['status'] != 'completed' or type(data['exit_code']) is not int or data['exit_code'] != 0
            or not isinstance(data['note'], str) or not isinstance(data['inputs'], dict)
            or not isinstance(data['outputs'], dict) or not data['outputs']
            or any(not _digest(digest) for digest in data['outputs'].values())
            or type(data['peak_bytes']) is not int or data['peak_bytes'] <= 0
            or _num(data['wall_seconds']) is None or data['wall_seconds'] < 0):
        raise ValueError('invalid completed stage receipt, resource measurements or bundle')
    return data, sha256(raw).hexdigest()


def _bound_json(run, name, stage, arm, *, bundle=None, required=False, predecessors=None):
    from v8_renal.worker_contract import receipt_path

    path, proof = run / name, receipt_path(run, stage, arm, None)
    have_path, have_proof = _regular_file(path), _regular_file(proof)
    if not required and not have_path and not have_proof:
        return None, None
    if not (have_path and have_proof):
        raise ValueError('private render requires aggregate and receipt parity for ' + stage)
    receipt, receipt_digest = _read_receipt(proof, stage, arm, None, bundle)
    if predecessors is not None and any(receipt['inputs'].get(key) != value for key, value in predecessors.items()):
        raise ValueError('private stage predecessor receipt digest changed for ' + stage)
    # Parse exactly the bytes hashed here. Do not follow any other path declared by a receipt.
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != receipt['outputs'].get(name):
        raise ValueError('private aggregate digest does not match its stage receipt for ' + stage)
    payload = json.loads(raw)
    if not isinstance(payload, dict) or payload.get('bundle') != receipt['bundle']:
        raise ValueError('private aggregate bundle does not match its stage receipt for ' + stage)
    return payload, receipt_digest


def _resources(run, bundle):
    rows, excluded = [], 0
    for path in sorted(run.glob('*.receipt.json')):
        match = RESOURCE_RECEIPT.fullmatch(path.name)
        if match is None or match[2] not in ARM_LABELS:
            continue  # deliberately exclude publish, its final summary and unrelated receipts
        stage, arm, fold = match.groups()
        fold = None if fold is None else int(fold)
        try:
            if not _regular_file(path):
                continue
            data, _ = _read_receipt(path, stage, arm, fold, bundle)
        except (ValueError, UnicodeError):
            excluded += 1
            continue
        rows.append((stage, ARM_LABELS[arm], fold, data['peak_bytes'],
                     data['peak_bytes'] / (1 << 20), data['wall_seconds']))
    order = ('audit', 'fit', 'score', 'renal-eval', 'contrasts')
    return sorted(rows, key=lambda r: (tuple(ARM_LABELS.values()).index(r[1]), order.index(r[0]),
                                      -1 if r[2] is None else r[2])), excluded


def _at(data, *keys):
    for key in keys:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def _status(data):
    value = _at(data, 'status')
    return value.capitalize() if value in STATUSES else 'Pending'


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


@dataclass(frozen=True)
class _Table:
    caption: str
    headings: tuple
    rows: list


@dataclass(frozen=True)
class _Section:
    id: str
    numeral: str
    title: str
    note: str
    tables: tuple


def _prediction_section(fit):
    rows, paired, clocks = [], [], []
    for cohort in RENAL[:2]:
        for horizon in HORIZONS:
            result = _at(fit, cohort, 'risk', horizon)
            for key, label in MODELS:
                score = _at(result, key)
                vals = _nums(score, 'auc', 'hajek_brier', 'ipcw_brier', 'n', 'cases', 'controls', 'unknown', 'effective_support')
                rows.append((cohort.capitalize(), int(horizon), label, *vals))
            for key, label in MODELS[1:]:
                x = _at(result, 'paired', key)
                if isinstance(x, dict):
                    paired.append((cohort.capitalize(), int(horizon), label, *_paired_values(x)))
    for cohort in RENAL:
        clocks.append((cohort.capitalize(), _at(fit, cohort, 'clinical_clock_sensitivity')))
    section = _Section('F6', 'I', 'STAR held-out risk prediction',
        'Cause-1 cumulative incidence at 365 and 1825 days; all models use matched held-out support. '
        'Higher AUROC and lower Brier are better. HT is the unnormalized IPCW Brier; Hajek normalizes by weight sum.', (
        _Table('Held-out prediction scores', ('Cohort', 'Day', 'Model', 'AUROC', 'Hajek Brier', 'HT Brier',
                                              'n', 'Cases', 'Controls', 'Unknown', 'Eff. n'), rows),
        _Table('Renal-4D minus matched comparator; fixed-fit component bootstrap',
               ('Cohort', 'Day', 'Comparator', *PAIRED_COLUMNS), paired),
    ))
    return section, clocks


PAIRED_COLUMNS = ('HT Brier delta', '95% CI', 'AUROC delta', '95% CI', 'Rows', 'Components', 'AUROC draws', 'Draws')


def _paired_values(x):
    return (_num(_at(x, 'brier_delta')), _ci(_at(x, 'brier_ci95')),
            _num(_at(x, 'auc_delta')), _ci(_at(x, 'auc_ci95')),
            *_nums(x, 'rows', 'components', 'auc_valid_draws', 'draws'))


def _contrast_section(fit, contrasts):
    rows = []
    if _status(contrasts) in ('Measured', 'Completed', 'Partial'):
        pairs = _at(contrasts, 'contrasts_vs_balanced')
        for arm in ('ABL_RENAL_ONLY', 'ABL_KIDNEY_FIRST'):
            for cohort in RENAL:
                d = _at(pairs, arm, cohort)
                rows.append((f'{ARM_LABELS[arm]} vs Balanced', cohort.capitalize(), *_paired_values(d)))
        for cohort in RENAL:
            d = _at(contrasts, 'renal_only_vs_kidney_first', cohort)
            rows.append(('Renal only vs Kidney first', cohort.capitalize(), *_paired_values(d)))
    source = _status(contrasts)
    mates = _at(fit, 'kidney', 'mates')
    mates_rows = []
    for key, title, metric in (
        ('conditional_nll', 'Conditional mate NLL', 'mean'),
        ('paired_first_lab_absolute_error', 'Absolute first SCr difference error (mg/dL)', 'mean'),
        ('cif_difference', 'Signed CIF difference', 'mean_signed_risk_difference'),
        ('cif_difference', 'IPCW CIF difference MSE', 'ipcw_difference_mse'),
    ):
        d = _at(mates, key)
        mates_rows.append((title, _num(_at(d, metric)), _num(_at(d, 'pairs'))))
    gap = _num(_at(mates, 'max_absolute_donor_term_gap'))
    mates_rows.append(('Maximum absolute shared donor log-rate gap', gap, None))
    return _Section('F7', 'II', 'Three-arm contrasts and mate donor cancellation',
        f'Arm contrasts: {source}. Candidate minus reference on common held-out endpoints. '
        'Kidney/living use 365-day risk; recovery uses the observed-use binary endpoint. '
        'Intervals are fixed-fit component bootstrap. Exact zero donor gap is the cancellation criterion, not an imputed value.', (
        _Table(f'Three-arm paired contrasts — {source}', ('Candidate vs reference', 'Cohort', *PAIRED_COLUMNS), rows),
        _Table('Kidney mate aggregates', ('Statistic', 'Observed', 'Pairs'), mates_rows),
    ))


def _attribution_section(fit):
    rows = []
    for cohort in RENAL[:2]:
        for horizon in HORIZONS:
            records = _at(fit, cohort, 'predictive_attribution', 'endpoints', f'cause1_cif_{horizon}d')
            for era in ERAS:
                for donor in DONOR_TYPES:
                    d = _at(records, era, donor)
                    if isinstance(d, dict):
                        numbers = _nums(_at(d, 'variance_allocation'), *BLOCKS) if _status(d) == 'Measured' else (None,) * 3
                        rows.append((cohort.capitalize(), int(horizon), era, donor.capitalize(), _status(d), *numbers,
                                     *_nums(d, 'variance_within_fold', 'variance_between_folds', 'prediction_variance', 'rows', 'scored_folds')))
    return _Section('F8', 'III', 'Three-block Shapley covariance',
        'Signed allocations Cov(block Shapley, predicted cause-1 risk) in risk squared. Blocks sum to within-fold '
        'variance, not total variance. Marginal strata overlap; no causal or preventability interpretation.', (
        _Table('Covariance allocation by era and donor status',
               ('Cohort', 'Day', 'Era', 'Donor status', 'Status', 'Donor', 'Recipient', 'Compat.',
                'Within', 'Between', 'Total', 'Rows', 'Folds'), rows),
    ))


def _curve(data, label):
    rows = []
    for item in _records(_at(data, 'curve')):
        gamma, low, high = _nums(item, 'gamma', 'lower', 'upper')
        if gamma is None or gamma < 1:
            continue
        bound = _ci([low, high]) if _at(item, 'ordered') is True else None
        outer = _ci(_at(item, 'component_bootstrap_outer_band')) if bound is not None else None
        rows.append((label, gamma, bound, outer, 'Ordered' if bound is not None else 'Unordered / unavailable',
                     *_nums(data, 'components', 'grid_tipping_point')))
    return sorted(rows, key=lambda r: r[1])


def _clock_rows(clocks):
    rows = []
    for cohort, d in clocks:
        for f in _records(_at(d, 'folds')):
            fold = _num(_at(f, 'outer_fold'))
            if type(fold) is not int or fold < 0:
                continue
            for clock, label in (('strict', 'Strict'), ('date_proxy', 'Date proxy (non-primary)')):
                values = _at(f, clock)
                brier, mae = _nums(values, 'binary_brier', 'lab_mae_mg_dl')
                for h in HORIZONS:
                    auc, hajek = _nums(_at(values, 'ipcw_risk', h), 'auc', 'hajek_brier')
                    if any(x is not None for x in (auc, hajek)):
                        rows.append((cohort, fold, label, int(h), auc, hajek, None, None))
                if brier is not None or mae is not None:
                    rows.append((cohort, fold, label, None, None, None, brier, mae))
    return rows


def _clock_prediction_table(clock):
    sensitivity = _at(clock, 'prediction_sensitivity')
    status = _status(sensitivity)
    rows = []
    if status == 'Measured':
        for horizon in HORIZONS:
            for key, label in MODELS[1:]:
                contrast = _at(sensitivity, 'paired', horizon, key)
                if isinstance(contrast, dict):
                    rows.append((int(horizon), label, *_paired_values(contrast)[:6]))
    return _Table(f'Date proxy vs strict (non-primary; not verified clinical availability) — {status}',
                  ('Horizon', 'Comparator', *PAIRED_COLUMNS[:6]), rows)


def _ancillary_section(fit, ancillary, clocks):
    labs, transfer = [], []
    for cohort, targets in (('kidney', ('Recipient SCr',)), ('living', ('Donor SCr', 'Recipient SCr'))):
        for i, target in enumerate(targets, 1):
            lane = _at(fit, cohort, 'lab_intervals', 'ensemble', f'lab{i}')
            for key, label in LAB_METHODS:
                d = _at(lane, 'metrics', key)
                labs.append((cohort.capitalize(), target, label, *_nums(d, 'observations', 'components', 'coverage',
                                        'simultaneous_coverage', 'width_mg_dl', 'empty', 'worst_tier_coverage', 'fallback_folds')))
    cohorts = _at(ancillary, 'cohorts')
    cni = _at(cohorts, 'thoracic_cni')
    primary = _at(cni, 'primary_365_day_composite')
    proxy = _at(cni, 'recorded_visit_date_sensitivity', 'primary_365_day_composite')
    recovery = _at(cohorts, 'recovery', 'sensitivity')
    xfer = _at(cohorts, 'renal_transfer')
    clock = _at(cohorts, 'clock_sensitivity')
    if clock is not None:
        clocks = [*clocks, *((c.capitalize(), _at(clock, 'cohorts', c)) for c in RENAL)]
    inner_rows = _clock_rows(clocks)
    prediction_table = _clock_prediction_table(clock)
    inner_tables = ()
    if inner_rows or not prediction_table.rows or any(_status(d) == 'Blocked' for _, d in clocks):
        title = 'Clock sensitivity (non-primary; inner development, not verified clinical availability)'
        if not inner_rows and any(_status(d) == 'Blocked' for _, d in clocks):
            title += ' — Blocked'
        inner_tables = (_Table(title, ('Cohort', 'Outer fold', 'Clock', 'Day', 'AUROC', 'Hajek Brier',
                                      'Binary Brier', 'SCr MAE mg/dL'), inner_rows),)
    cni_rows = _curve(_at(primary, 'dvds'), 'Strict CNI 365-day composite') if _status(primary) == 'Measured' else []
    proxy_rows = _curve(_at(proxy, 'dvds'), 'Recorded visit dates (non-primary)') if _status(proxy) == 'Measured' else []
    recovery_rows = _curve(_at(recovery, 'dvds_overlap_hypothetical_use_mean'), 'Recovery overlap') if _status(recovery) == 'Measured' else []
    bounds = _ci(_at(recovery, 'manski_sample'))  # identified even if overlap sensitivity is blocked
    if _status(xfer) == 'Measured':
        for target in ('thoracic90', 'thoracic365'):
            for f in _records(_at(xfer, 'target_studies', target)):
                fold = _num(_at(f, 'fold'))
                label = dict(TRANSFER_METHODS).get(_at(f, 'lane')) if isinstance(_at(f, 'lane'), str) else None
                if type(fold) is not int or fold < 0 or label is None:
                    continue
                lab = _at(f, 'lab', '1')
                transfer.append((target, fold, label, *_nums(lab, 'observations', 'components', 'simultaneous_coverage', 'width_mg_dl'),
                                 *_nums(f, 'source_steps', 'target_steps')))
    dvds_columns = ('Scope', 'Gamma', 'Bounds', 'Outer band', 'Ordering', 'Components', 'Tipping Gamma')
    return _Section('F9', 'IV', 'SCr intervals, CNI sensitivity, recovery and transfer',
        'CQR coverage is empirical component-simultaneous coverage; width is row-mean in mg/dL. '
        'CNI DVDS describes the recorded-regime composite association (renal events or death); not a sustained-regimen effect. '
        'Recovery bounds concern hypothetical use if recovered, not an ATE. Recipient SCr transfer is isolated from the primary weights.', (
        _Table('SCr pooled and CsC CQR', ('Cohort', 'Lab', 'Method', 'Labs', 'Components', 'Row cov.', 'Simul. cov.',
                                         'Width mg/dL', 'Empty', 'Worst tier cov.', 'Fallback folds'), labs),
        _Table(f'Primary clock, strict CNI DVDS — {_status(primary)}', dvds_columns, cni_rows),
        _Table(f'Recovery sensitivity — {_status(recovery)}', ('Estimand', 'Bounds'),
               [('Manski sample bounds: hypothetical use if recovered', bounds)]),
        _Table('Recovery overlap DVDS on supported data', dvds_columns, recovery_rows),
        _Table(f'Isolated recipient SCr transfer — {_status(xfer)}', ('Target', 'Fold', 'Lane', 'Labs', 'Components',
                'Simul. cov.', 'Width mg/dL', 'Source steps', 'Target steps'), sorted(transfer)),
        _Table(f'Recorded visit date CNI sensitivity (non-primary) — {_status(proxy)}', dvds_columns, proxy_rows),
        *inner_tables,
        prediction_table,
    ))


def _resources_section(resources, excluded, ancillary, *, accelerator=None):
    gates = []
    for code in GATES:
        record = _at(ancillary, 'gates', code)
        passed = _at(record, 'pass')
        gates.append((code, 'Pass' if passed is True else 'Fail' if passed is False else 'Pending'))
    if accelerator is None:
        title, caption = 'Measured worker peak RSS and wall time', 'Per-worker resource measurements'
        note = ('One point per completed, same-bundle StageReceipt; overlaid points may coincide. Peak is native worker RSS '
                '(bytes or MiB), not Python heap or summed memory. Wall time is seconds per stage process, not run elapsed time. '
                f'{excluded} invalid or mismatched resource receipt(s) omitted. No checkpoint or shard bytes were read.')
    else:
        status, receipt_digest = accelerator
        title, caption = 'A100 whole-run host peak RSS and wall time', 'A100 process measurements'
        note = (f'Registry receipt status: {status}. Receipt SHA-256: {receipt_digest}. '
                'This is one whole-run host process, not isolated CPU workers or GPU VRAM. '
                'The split-worker memory gate is unmeasured. No checkpoint, shard or raw archive was read.')
    return _Section('F10', 'V', title, note, (
        _Table(caption, ('Stage', 'Arm', 'Fold', 'Peak bytes', 'Peak MiB', 'Wall s'), resources),
        _Table('Recorded gates (renderer makes no promotion decision)', ('Gate', 'Result'), gates),
    ))


# Static print marks: colour plus shape, never colour alone. Matching tables are the accessible data view.
SURFACE, INK, MUTED, GRID = '#fcfcfb', '#151c23', '#52514e', '#e1e0d9'
COLORS = ('#2a78d6', '#eb6834', '#1baf7a')
MARKERS = ('o', 's', '^')


def _axis(ax, title, xlabel):
    from matplotlib.ticker import MaxNLocator

    ax.set_title(title, loc='left', fontweight='bold', pad=8)
    ax.set_xlabel(xlabel)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color=GRID, linewidth=.65)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    for key in ('left', 'right', 'top'):
        ax.spines[key].set_visible(False)
    ax.spines['bottom'].set_color('#c3c2b7')
    ax.tick_params(axis='both', length=0, pad=4, labelcolor=MUTED)


def _blank(ax, title, text='Not measured'):
    ax.set_axis_off()
    ax.set_title(title, loc='left', fontweight='bold', pad=8)
    ax.text(.5, .5, text, color=MUTED, ha='center', va='center', transform=ax.transAxes)


def _dotplot(ax, title, xlabel, categories, series, *, zero=False, legend=False, missing='Not measured'):
    """Series are (label, positions, centers, intervals); draw only observed marks."""
    if not any(x is not None or ci is not None for _, _, points, cis in series
               for x, ci in zip(points, cis)):
        _blank(ax, title, missing)
        return
    _axis(ax, title, xlabel)
    if zero:
        ax.axvline(0, color=MUTED, linewidth=.8, linestyle='--', zorder=1)
    for j, (label, y, points, cis) in enumerate(series):
        color, mark = COLORS[j], MARKERS[j]
        offset = (j - (len(series) - 1) / 2) * .21
        yy = [i + offset for i in y]
        for yi, span in zip(yy, cis):
            if span is not None:
                ax.hlines(yi, *span, linewidth=1.4, color=color, zorder=2)
        coords = [(p, yi) for p, yi in zip(points, yy) if p is not None]
        if coords or any(span is not None for span in cis):
            ax.plot([p for p, _ in coords], [yi for _, yi in coords], linestyle='none', marker=mark,
                    markersize=5.5, markerfacecolor=color, markeredgecolor=INK, markeredgewidth=.45, label=label, zorder=3)
    ax.set_yticks(range(len(categories)), categories)
    ax.set_ylim(len(categories) - .55, -.55)
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, -.25), ncol=min(2, len(labels)),
                  frameon=False, borderaxespad=0, handletextpad=.2, columnspacing=.8)


def _fig_prediction(fig, section):
    rows = section.tables[0].rows
    labels = [f'{c} · {h} d' for c, h, *_ in rows[::3]]
    axes = fig.subplots(1, 2)
    for ax, metric, col in zip(axes, ('AUROC', 'Hajek Brier'), (3, 4)):
        series = [(label, range(len(labels)), [r[col] for r in rows[j::3]], [None] * len(labels))
                  for j, (_, label) in enumerate(MODELS)]
        _dotplot(ax, metric, 'IPCW-weighted score', labels, series, legend=True)


def _fig_contrasts(fig, section):
    rows, mates = [t.rows for t in section.tables]
    state = section.tables[0].caption.split(' — ')[-1]
    ax0, ax1 = fig.subplots(1, 2)
    labels = [f'{pair}\n{cohort}' for pair, cohort, *_ in rows]
    for ax, metric, col in ((ax0, 'HT Brier', 2), (ax1, 'AUROC', 4)):
        s = [(metric, range(len(rows)), [r[col] for r in rows], [r[col + 1] for r in rows])]
        _dotplot(ax, metric, 'Candidate minus reference', labels, s, zero=True,
                 missing=f'{state} / no measured contrast')
        ax.tick_params(axis='y', labelsize=6.6)
    gap = mates[-1][1]
    gap_text = 'not measured' if gap is None else ('0.0 (exact cancellation)' if gap == 0 else f'{gap:g} (nonzero)')
    fig.supxlabel('Donor gap: ' + gap_text, fontsize=9, fontweight='bold', color=INK)


def _fig_attribution(fig, section):
    from matplotlib.ticker import FuncFormatter

    rows = section.tables[0].rows
    axes = fig.subplots(2, 2)
    for i, (cohort, horizon) in enumerate((c, int(h)) for c in ('Kidney', 'Living') for h in HORIZONS):
        d = [r for r in rows if r[0] == cohort and r[1] == horizon and any(v is not None for v in r[5:8])]
        d = [r for r in d if (r[2] == 'all') == (r[3] == 'All')] or d
        labels = [f'{r[2].capitalize()} · {r[3]}' for r in d]
        s = [(name.capitalize(), range(len(d)), [r[5 + j] for r in d], [None] * len(d))
             for j, name in enumerate(BLOCKS)]
        ax = axes.flat[i]
        _dotplot(ax, f'{cohort} · {horizon} d', 'Shapley covariance (risk²)', labels, s, zero=True, legend=True)
        ax.tick_params(axis='y', labelsize=7)
        if d:
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.2g}'))


def _fig_cni(ax, rows, empty):
    title = 'C  |  Strict CNI DVDS'
    if not any(r[2] is not None for r in rows):
        _blank(ax, title, empty)
        return
    _axis(ax, title, 'Gamma (assignment sensitivity)')
    ax.set_ylabel('Risk difference')
    x = [r[1] for r in rows]
    missing = float('nan')  # break the line and ribbon across unmeasured/unordered entries
    lo, hi = ([r[2][i] if r[2] is not None else missing for r in rows] for i in (0, 1))
    band_lo, band_hi = ([r[3][i] if r[3] is not None else missing for r in rows] for i in (0, 1))
    ax.axhline(0, color=MUTED, linewidth=.8, linestyle=':')
    ax.fill_between(x, band_lo, band_hi, color=COLORS[0], alpha=.12)
    ax.errorbar([r[1] for r in rows if r[3] is not None],
                [(r[3][0] + r[3][1]) / 2 for r in rows if r[3] is not None],
                yerr=[(r[3][1] - r[3][0]) / 2 for r in rows if r[3] is not None],
                color=COLORS[0], alpha=.33, fmt='none', capsize=2, label='Outer band')
    ax.plot(x, lo, color=COLORS[0], marker='o', markersize=4, linewidth=1.2, label='Lower')
    ax.plot(x, hi, color=COLORS[1], marker='s', markersize=4, linestyle='--', linewidth=1.2, label='Upper')
    ax.set_xticks(x)
    ax.legend(loc='upper left', bbox_to_anchor=(0, -.29), ncol=3, frameon=False,
              borderaxespad=0, columnspacing=.8, handletextpad=.35)


def _fig_ancillary(fig, section):
    labs, cni, recovery, _, transfer, *_ = section.tables
    axes = fig.subplots(3, 2)
    labels = [f'{r[0]} · {r[1]}' for r in labs.rows[::2]]
    for ax, title, unit, col in ((axes[0, 0], 'A  |  SCr CQR coverage', 'Component-simultaneous coverage', 6),
                                 (axes[0, 1], 'B  |  SCr CQR width', 'Mean width (mg/dL)', 7)):
        s = [(name, range(len(labels)), [r[col] for r in labs.rows[j::2]], [None] * len(labels))
             for j, (_, name) in enumerate(LAB_METHODS)]
        _dotplot(ax, title, unit, labels, s, legend=True)
    _fig_cni(axes[1, 0], cni.rows, cni.caption.split(' — ')[-1] + ' / not measured')
    ax = axes[1, 1]
    bounds = recovery.rows[0][1]
    if bounds is None:
        _blank(ax, 'D  |  Recovery Manski bounds', 'Not measured')
    else:
        _axis(ax, 'D  |  Recovery Manski bounds', 'Hypothetical use probability')
        ax.hlines(0, *bounds, linewidth=2, color=COLORS[0])
        ax.plot(bounds, [0, 0], 'o', color=COLORS[0], markersize=5.5)
        ax.set(xlim=(-.035, 1.035), ylim=(-1, 1), yticks=[])
        ax.annotate(_format(bounds), ((bounds[0] + bounds[1]) / 2, 0), xytext=(0, 10),
                    textcoords='offset points', ha='center', color=INK)
    rows = transfer.rows
    keys = sorted({(t, f) for t, f, *_ in rows})
    labels = [f'{t} · f{f}' for t, f in keys]
    for ax, title, unit, col in ((axes[2, 0], 'E  |  SCr transfer coverage', 'Component-simultaneous coverage', 5),
                                 (axes[2, 1], 'F  |  SCr transfer width', 'Mean width (mg/dL)', 6)):
        s = []
        for _, label in TRANSFER_METHODS:
            points = {(r[0], r[1]): r[col] for r in rows if r[2] == label}
            s.append((label, range(len(keys)), [points.get(k) for k in keys], [None] * len(keys)))
        _dotplot(ax, title, unit, labels, s, legend=True, missing=transfer.caption.split(' — ')[-1])
        ax.tick_params(axis='y', labelsize=7)


def _fig_resources(fig, section):
    rows = section.tables[0].rows
    keys = list(dict.fromkeys((r[0], r[1]) for r in rows))
    labels = [f'{arm} · {stage}' for stage, arm in keys]
    for ax, title, unit, col in zip(fig.subplots(1, 2), ('Peak RSS', 'Wall time'), ('MiB per process', 'Seconds per process'), (4, 5)):
        s = [(title, [keys.index((r[0], r[1])) for r in rows], [r[col] for r in rows], [None] * len(rows))]
        _dotplot(ax, title, unit, labels, s)


def _save_figures(sections, out):
    import matplotlib as mpl
    from matplotlib.figure import Figure

    settings = {'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9,
                'axes.labelsize': 8, 'legend.fontsize': 7, 'text.color': INK, 'axes.labelcolor': INK,
                'axes.facecolor': SURFACE, 'figure.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
                'svg.fonttype': 'path', 'svg.hashsalt': 'renal4d-private-v81', 'text.parse_math': False}
    layouts = ((_fig_prediction, 3.05), (_fig_contrasts, 4.4), (_fig_attribution, 6.15),
               (_fig_ancillary, 7.05), (_fig_resources, 4.65))
    names = []
    with mpl.rc_context(settings):
        for section, (draw, height) in zip(sections, layouts, strict=True):
            fig = Figure(figsize=(7.45, height), layout='constrained')
            draw(fig, section)
            for ext, metadata in (('png', {'Software': 'Renal-4D private renderer'}),
                                  ('svg', {'Date': None, 'Creator': 'Renal-4D private renderer', 'Title': section.title})):
                name = f'{section.id}.{ext}'
                with (out / name).open('xb') as dest:
                    fig.savefig(dest, format=ext, dpi=300, metadata=metadata)
                names.append(name)
            fig.clear()
    return names


def _format(value):
    if value is None:
        return 'Not measured'
    if isinstance(value, tuple):
        return '[' + ', '.join(_format(x) for x in value) + ']'
    return f'{value:.6g}' if isinstance(value, float) else str(value)


TITLE = 'Renal-4D v8.1 | Private evidence report'
REPORT_NOTE = ('Restricted · Aggregate evidence only. Missing values are not zero. '
               'Date-proxy and recorded-visit clock sensitivity are non-primary and not promotion evidence.')


def _html(sections, out, arm, bundle):
    body = []
    for sec in sections:
        svg = b64encode((out / f'{sec.id}.svg').read_bytes()).decode('ascii')
        body.append(f'<section><h2 id="{sec.id}">{sec.id} · {escape(sec.title)}</h2><figure>'
                    f'<img src="data:image/svg+xml;base64,{svg}" alt="{escape(sec.title)}; see Table {sec.numeral} for values.">'
                    f'<figcaption>{escape(sec.note)}</figcaption></figure><h3>Table {sec.numeral} · {escape(sec.title)}</h3>')
        for table in sec.tables:
            headers = ''.join(f'<th scope="col">{escape(cell)}</th>' for cell in table.headings)
            rows = ''.join('<tr>' + ''.join(f'<td>{escape(_format(cell))}</td>' for cell in row) + '</tr>' for row in table.rows)
            if not rows:
                rows = f'<tr><td colspan="{len(table.headings)}">Not measured</td></tr>'
            body.append(f'<table><caption>{escape(table.caption)}</caption><thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table>')
        body.append('</section>')
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{TITLE}</title>
<style>
@page{{size:A4 portrait;margin:14mm 13mm}} :root{{color-scheme:light}}
body{{font:14px/1.42 system-ui,"Segoe UI",sans-serif;color:#151c23;background:#fff;margin:24px auto;max-width:980px;padding:0 18px}}
header{{border-top:5px solid #184f95;border-bottom:1px solid #c3c2b7;margin-bottom:1rem;padding:.65rem 0}}
h1{{font-size:1.7em;line-height:1.12;margin:0 0 .4rem}} h2{{font-size:1.35em;margin:1.3rem 0 .4rem}} h3{{font-size:1.1em;margin:1.15rem 0 .4rem}}
h2,h3,caption{{break-after:avoid}} p{{margin:.25rem 0}} code{{overflow-wrap:anywhere}}
figure{{margin:0;break-inside:avoid}} figure img{{display:block;width:100%;height:auto}}
figcaption{{border-left:2px solid #2a78d6;padding:.25rem .6rem;color:#41464d;font-size:.88em}}
table{{width:100%;border-collapse:collapse;margin:.55rem 0 1rem;font-size:.85em;font-variant-numeric:tabular-nums}}
caption{{text-align:left;font-weight:650;margin-bottom:.18rem}} th,td{{padding:.20rem .28rem;border-bottom:1px solid #d6dadd;text-align:left;vertical-align:top}}
th{{font-weight:650;background:#eef3f9}} tbody tr:nth-child(even){{background:#f8f9fb}} tr{{break-inside:avoid}}
@media screen and (max-width:680px){{section{{overflow-x:auto}}}}
@media print{{body{{max-width:none;margin:0;padding:0;font-size:9.6pt}}table{{font-size:7.7pt}}thead{{display:table-header-group}}header{{margin-bottom:.55rem}}section+section{{break-before:page}}}}
</style></head><body><header><h1>{TITLE}</h1><p>{escape(REPORT_NOTE)}</p>
<p>Arm <strong>{escape(arm)}</strong> · Bundle SHA-256 <code>{escape(bundle)}</code></p></header><main>{''.join(body)}</main></body></html>'''


def _markdown(sections, arm, bundle):
    out = [f'# {TITLE}', '', REPORT_NOTE, '', f'Arm `{arm}` · Bundle SHA-256 `{bundle}`']
    def row(values):
        return '| ' + ' | '.join(_format(v).replace('|', r'\|').replace('<', '&lt;') for v in values) + ' |'
    for sec in sections:
        out += ['', f'## {sec.id} · {sec.title}', '', f'![{sec.title}]({sec.id}.png)', '', sec.note, '',
                f'## Table {sec.numeral} · {sec.title}']
        for t in sec.tables:
            out += ['', f'### {t.caption}', '', row(t.headings), row(['---'] * len(t.headings))]
            out.extend(row(r) for r in (t.rows or [(None,) * len(t.headings)]))
    return '\n'.join(out) + '\n'


def _tex_escape(value):
    text = _format(value).translate(str.maketrans({'·': '-', '—': '-', '–': '-', '²': '2'}))
    escaped = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_',
               '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}',
               '<': r'\textless{}', '>': r'\textgreater{}', '|': r'\textbar{}'}
    return ''.join(escaped.get(c, c) for c in text)


def _tex(sections, arm, bundle):
    out = [r'\documentclass[a4paper,10pt]{article}', r'\usepackage[T1]{fontenc}',
           r'\usepackage[margin=13mm]{geometry}', r'\usepackage{graphicx,booktabs,longtable,array}',
           r'\begin{document}', r'\section*{' + _tex_escape(TITLE) + '}', _tex_escape(REPORT_NOTE),
           r'\par Arm ' + _tex_escape(arm) + r'\par Bundle SHA-256 \texttt{' + bundle + '}']
    def row(values):
        return ' & '.join(map(_tex_escape, values)) + r' \\'
    for sec in sections:
        out += [r'\clearpage', r'\section*{' + _tex_escape(f'{sec.id}: {sec.title}') + '}',
                r'\noindent\includegraphics[width=\linewidth]{' + sec.id + '.png}',
                r'\par ' + _tex_escape(sec.note), r'\section*{' + _tex_escape(f'Table {sec.numeral}: {sec.title}') + '}']
        for t in sec.tables:
            out += [r'\subsection*{' + _tex_escape(t.caption) + '}', r'\begingroup\scriptsize\setlength{\tabcolsep}{2pt}',
                    r'\begin{longtable}{@{}' + ('>{\\raggedright\\arraybackslash}p{%.4f\\linewidth}' %
                                               (.92 / len(t.headings))) * len(t.headings) + r'@{}}',
                    r'\toprule', row(t.headings), r'\midrule\endhead']
            out += [row(r) for r in (t.rows or [(None,) * len(t.headings)])]
            out += [r'\bottomrule', r'\end{longtable}\endgroup']
    return '\n'.join([*out, r'\end{document}', ''])


def _pdf_browser():
    if os.name == 'nt':
        edge = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
        if edge.is_file():
            return str(edge)
        raise RuntimeError('Edge executable was not found at the registered Windows path')
    if sys.platform == 'linux':
        for name in ('chromium', 'google-chrome', 'microsoft-edge'):
            if browser := shutil.which(name):
                return browser
        raise RuntimeError('PDF printing on Linux requires chromium, google-chrome, or microsoft-edge on PATH')
    raise RuntimeError('headless PDF printing is supported on Windows and Linux only')


def _pdf_signature(st):
    if not stat.S_ISREG(st.st_mode) or getattr(st, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError('private PDF output is not a regular local file')
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _wait_for_pdf(path, *, timeout=10., poll=.1):
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    deadline, previous = monotonic() + timeout, None
    while True:
        try:
            current = _pdf_signature(path.lstat())
            if current[2] and current == previous:
                with path.open('rb') as stream:
                    if _pdf_signature(os.fstat(stream.fileno())) == current:
                        reader = PdfReader(stream, strict=True)
                        boxes = [(float(p.mediabox.width), float(p.mediabox.height)) for p in reader.pages]
                        if _pdf_signature(os.fstat(stream.fileno())) == current == _pdf_signature(path.lstat()):
                            if not boxes or any(abs(w - 595.28) > 2 or abs(h - 841.89) > 2 for w, h in boxes):
                                raise ValueError('private PDF is not A4')
                            return {'pages': len(boxes), 'bytes': current[2]}
            previous = current
        except (OSError, PdfReadError):
            # A Windows helper process can still hold the PDF or be writing its trailer.
            previous = None
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise RuntimeError('browser exited 0 but did not produce a stable, readable PDF before the flush deadline')
        sleep(min(poll, remaining))


def _edge_pdf(html_path, pdf_path):
    browser = _pdf_browser()
    if _regular_file(pdf_path):
        raise FileExistsError('refusing to overwrite a PDF')
    with TemporaryDirectory(prefix='.browser-', dir=pdf_path.parent) as state:
        scratch = Path(state)
        for name in ('profile', 'cache', 'temp'):
            (scratch / name).mkdir()
        env = dict(os.environ, TEMP=str(scratch / 'temp'), TMP=str(scratch / 'temp'), TMPDIR=str(scratch / 'temp'))
        args = [browser, '--headless=new', '--no-first-run', '--no-default-browser-check',
                '--disable-background-networking', '--disable-component-update', '--disable-sync',
                '--disable-extensions', '--disable-breakpad', '--no-proxy-server',
                '--host-resolver-rules=MAP * ~NOTFOUND', '--no-pdf-header-footer',
                f'--user-data-dir={scratch / "profile"}', f'--disk-cache-dir={scratch / "cache"}',
                f'--crash-dumps-dir={scratch / "temp"}', f'--print-to-pdf={pdf_path}', html_path.as_uri()]
        try:
            child = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   cwd=scratch, env=env, timeout=90, check=False)
        except subprocess.TimeoutExpired:
            raise RuntimeError('headless browser timed out before PDF verification') from None
        if child.returncode != 0:
            raise RuntimeError(f'headless browser print failed with exit {child.returncode}; check browser and sandbox setup')
        return _wait_for_pdf(pdf_path)


def render_private_bundle(run_dir, *, arm):
    """Render only receipted, allowlisted aggregates under the approved timestamped run."""
    started = perf_counter()
    if arm not in ARM_LABELS:
        raise ValueError('unregistered private rendering arm')
    run = _approved_run(run_dir)
    fit, score_digest = _bound_json(run, f'fit-{arm}.json', 'score', arm, required=True)
    verify_fit_outputs(fit, arm)
    if fit['status'] != 'completed' or any(r['status'] != 'measured' for r in fit['cohorts'].values()):
        raise ValueError('publish requires a completed fit, not a partial one')
    bundle = fit['bundle']
    ancillary, _ = _bound_json(run, f'renal-eval-{arm}.json', 'renal-eval', arm, bundle=bundle,
                               predecessors={f'score-{arm}.receipt.json': score_digest})
    if ancillary is not None and (ancillary.get('arm') != arm or ancillary.get('status') not in ('completed', 'partial')
                                  or not isinstance(ancillary.get('cohorts'), dict)):
        raise ValueError('invalid ancillary aggregate arm, cohorts or status')
    contrasts, _ = _bound_json(run, 'contrasts.json', 'contrasts', 'ABL_RENAL_ONLY', bundle=bundle)
    stage_rows, excluded = _resources(run, bundle)
    cohort = fit['cohorts']
    prediction, clocks = _prediction_section(cohort)
    sections = (prediction, _contrast_section(cohort, contrasts), _attribution_section(cohort),
                _ancillary_section(cohort, ancillary, clocks), _resources_section(stage_rows, excluded, ancillary))
    return _stage_private_report(run, sections, arm, bundle, len(cohort), started)


def render_a100_bundle(run_dir):
    """Render a finalized five-seed aggregate, never the registry arrays or training checkpoints."""
    from v7_sota.release import HERE, configurations, fingerprint, validate_receipt, verify_frozen

    started = perf_counter()
    run = _approved_run(run_dir)
    source = run / 'results_a100_v8.json'
    if not _regular_file(source):
        raise ValueError('render-a100 needs the finalized results_a100_v8.json aggregate')
    raw = source.read_bytes()
    receipt = validate_receipt(json.loads(raw))
    conf, verified, env = (receipt[k] for k in ('configuration', 'verification', 'environment'))
    if (receipt['stage'] != 'a100' or receipt['scope'] != 'registry-private' or receipt['status'] == 'pending'
            or conf['analysis_lane'] != 'renal_only' or verified['run_kind'] != 'registry_fit'):
        raise ValueError('render-a100 accepts only a finalized renal-only accelerator fit receipt')
    legacy, cfg = configurations()
    bundle = fingerprint()
    if (conf['code_sha256'] != bundle or conf['protocol_sha256'] != sha256((HERE / 'protocol.json').read_bytes()).hexdigest()
            or conf['protocol'] != 'v8' or conf['evaluation'] != cfg['renal_4d']['evaluation']
            or conf['seeds'] != list(range(legacy['seed'], legacy['seed'] + 5))
            or any(verified.get(k) != v for k, v in verify_frozen().items())):
        raise ValueError('accelerator receipt does not match the locked executables, protocol, or seeds')
    vram = _at(env, 'vram_bytes')
    gpu = _at(env, 'gpu')
    if (env.get('device') != 'cuda' or not isinstance(gpu, str) or 'A100' not in gpu
            or type(vram) is not int or vram < 75 * (1 << 30)
            or not all(env.get(k) is True for k in ('bf16_verified', 'cuda_allocator_oom_verified', 'sota_tabm_step_verified'))):
        raise ValueError('accelerator receipt lacks verified native BF16, sota_tabm or allocator replay on an A100 80 GB')
    resource = receipt.get('resources')
    peak, wall = _nums(resource, 'peak_rss_bytes', 'wall_seconds')
    if type(peak) is not int or peak <= 0 or wall is None or wall <= 0:
        raise ValueError('accelerator receipt is not finalized with native host process measurements')
    if _at(receipt, 'gates', 'G_MEMORY', 'pass') is not None:
        raise ValueError('whole-run A100 measurements cannot certify the split-worker memory gate')
    cohorts = receipt['cohorts']
    if any(_status(cohorts.get(n)) != 'Measured' for n in RENAL):
        raise ValueError('accelerator rendering requires measured primary renal results in all three families')
    renal = {n: cohorts[n] for n in RENAL}
    ancillary = {'cohorts': cohorts, 'gates': receipt.get('gates')}
    digest = sha256(raw).hexdigest()
    arm = 'ABL_RENAL_ONLY'
    prediction, clocks = _prediction_section(renal)
    resources = [('A100 whole run', ARM_LABELS[arm], None, peak, peak / (1 << 20), wall)]
    sections = (prediction, _contrast_section(renal, None), _attribution_section(renal),
                _ancillary_section(renal, ancillary, clocks),
                _resources_section(resources, 0, ancillary, accelerator=(receipt['status'], digest)))
    out = _stage_private_report(run, sections, arm, bundle, len(renal), started)
    return {**out, 'arm': arm, 'receipt_sha256': digest}


def _stage_private_report(run, sections, arm, bundle, row_count, started):
    from v8_renal.worker_contract import sha_file, validate_private_path

    dest = validate_private_path(run / 'private-render', run)
    lock = validate_private_path(run / '.private-render.lock', run)

    def require_absent():
        try:
            dest.lstat()
        except FileNotFoundError:
            return
        raise FileExistsError('private-render already exists; it will not be replaced')

    # Serialize local publishers: POSIX rename can otherwise replace an empty directory.
    with lock.open('x', encoding='utf-8'):
        pass
    try:
        require_absent()
        with TemporaryDirectory(prefix='.private-render-', dir=run) as work:
            out = validate_private_path(work, run, must_exist=True)
            names = _save_figures(sections, out)
            tables = [{'figure': s.id, 'table': s.numeral, 'title': s.title, 'note': s.note,
                       'parts': [vars(t) for t in s.tables]} for s in sections]
            for name, text in (('private_report.md', _markdown(sections, arm, bundle)),
                               ('private_report.html', _html(sections, out, arm, bundle)),
                               ('private_report.tex', _tex(sections, arm, bundle)),
                               ('private_tables.json', json.dumps({'arm': arm, 'bundle': bundle, 'sections': tables},
                                                                 indent=2, ensure_ascii=False, allow_nan=False) + '\n')):
                with (out / name).open('x', encoding='utf-8') as stream:
                    stream.write(text)
                names.append(name)
            pdf = out / 'private_report.pdf'
            info = _edge_pdf(out / 'private_report.html', pdf)
            names.append(pdf.name)
            digests = {(dest / name).relative_to(run).as_posix(): sha_file(out / name) for name in names}
            require_absent()
            out.rename(dest)
    finally:
        lock.unlink()
    return {'bundle': bundle, 'outputs': digests, 'pdf': info, 'rows': row_count,
            'wall_seconds': perf_counter() - started}
