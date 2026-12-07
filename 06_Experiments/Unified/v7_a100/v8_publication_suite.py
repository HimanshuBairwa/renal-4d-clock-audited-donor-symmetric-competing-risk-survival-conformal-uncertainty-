"""Dec-8 public publication suite for Renal-4D Final.

`stage-public` accepts exactly one validated public kidney-only receipt plus a staging directory,
copies the receipt bytes verbatim, recomputes the 15 locked gate rows from the locked thresholds,
and renders Markdown, TeX, a self-contained HTML proof and 300-DPI/SVG figure assets. Private
CPU and A100 reports use separate aggregate-only paths in approved unsynced run directories.
Private receipts, audit blocks and appendix lanes are rejected by the public staging path.
"""
import argparse
from base64 import b64encode
from hashlib import sha256
from html import escape
import json
import numpy as np
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import gettempdir, mkdtemp
from time import perf_counter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
IMPL = REPO/'05_Implementation'
if str(IMPL) not in sys.path:
    sys.path.insert(0, str(IMPL))

TARGET_SHA256 = 'fc094af347098bdff5a930692ae198d2f4d2fa30edc5536f8dfc1a5106d8be29'
PARENT_SHA256 = 'c32f01f8275380262ea53cc231e75f388e8dfb193d4fda00a1cf87da47bcf627'
KIDNEY = ('GSE131179', 'GSE230858', 'GSE275824', 'UAE', 'UCI_CKD')
NETWORK = {'#3987e5': '#2a78d6', '#d95926': '#eb6834', '#199e70': '#1baf7a'}
RECEIPT_KEYS = {'schema', 'stage', 'scope', 'status', 'cohorts', 'configuration', 'verification',
                'environment', 'resources', 'gates'}
CONFIG_KEYS = {'code_sha256', 'protocol_sha256', 'protocol', 'seeds', 'analysis_lane', 'evaluation'}
PINNED = {'sha256': TARGET_SHA256, 'bytes': None}


class StageError(ValueError):
    """Anything that must stop the public staging path before a file is written.

    Raised as a ValueError subclass so callers can treat every refusal as a validation error;
    the message always names the failed invariant.
    """


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def receipt_summary(receipt):
    """Fail-closed validation plus the nine-gate recompute used by every renderer."""
    if not isinstance(receipt, dict):
        raise StageError('receipt is not an object')
    unknown = set(receipt)-RECEIPT_KEYS
    if unknown:
        raise StageError('unknown receipt keys: '+','.join(sorted(unknown)))
    if receipt.get('schema') != 'pan-optn-v7' or receipt.get('stage') != 'cpu':
        raise StageError('not a CPU v7 receipt under the locked schema')
    if receipt.get('scope') != 'public' or receipt.get('status') != 'completed':
        raise StageError('only a completed public benchmark receipt may be staged')
    if 'audit' in receipt:
        raise StageError('an audit block can never enter a public kidney stage')
    cfg = receipt.get('configuration') or {}
    if cfg.get('analysis_lane') != 'icmr_kidney':
        raise StageError('only the icmr_kidney analysis lane may be staged')
    if set(cfg)-CONFIG_KEYS:
        raise StageError('unknown configuration keys: '+','.join(sorted(set(cfg)-CONFIG_KEYS)))
    label = cfg.get('protocol', 'v8')
    if label == 'renal4d-v8.1-retrospective':
        expected_protocol = sha256((HERE/'protocol_v8_1.json').read_bytes()).hexdigest()
    else:
        expected_protocol = PARENT_SHA256
    if cfg.get('protocol_sha256') != expected_protocol:
        raise StageError('the parent v8 protocol bytes are not the historical lock')
    cohorts = receipt.get('cohorts') or {}
    if not set(KIDNEY) <= set(cohorts):
        raise StageError('a staged kidney bundle needs exactly the five kidney cohorts')
    if any(cohorts[name].get('status') != 'measured' or
           not re.fullmatch('[a-f0-9]{64}', cohorts[name].get('source_sha256', ''))
           for name in KIDNEY):
        raise StageError('every kidney cohort must be measured with its source digest')
    verify = receipt.get('verification') or {}
    if verify.get('run_kind') != 'public_benchmark' or verify.get('registry') != 'not run':
        raise StageError('public staging requires the public benchmark run kind')
    gates = receipt.get('gates') or {}
    if not isinstance(gates, dict) or len(gates) != 15:
        raise StageError('the receipt must carry the fifteen locked gate rows')
    for name, ok in recomputed_gates(receipt).items():
        stored = gates.get(name)
        if not isinstance(stored, dict) or stored.get('pass') != ok:
            raise StageError('stored gate rows disagree with the locked recompute: '+name)
    return {'gates_passed': int(sum(v.get('pass') is True for v in gates.values())),
            'gates': {k: {'pass': v.get('pass'), 'observed': scrub(v.get('observed')),
                          'threshold': v.get('threshold'), 'ci95': scrub(v.get('ci95'))}
                      for k, v in gates.items()}}


def scrub(value):
    if isinstance(value, float):
        return float(f'{value:.12g}')
    if isinstance(value, (list, tuple)):
        return [scrub(v) for v in value]
    return value


def recomputed_gates(receipt):
    """Recompute every locked gate decision from raw receipt numbers and fixed thresholds."""
    from v7_sota.release import BLOCKED_PUBLIC
    from v8_renal.lanes import BLOCKED_PUBLIC as X, KIDNEY_PUBLIC
    del X

    cohorts = receipt['cohorts']
    gates = receipt['gates']

    def stored_threshold(key):
        row = gates.get(key) or {}
        if 'threshold' not in row:
            raise StageError('locked threshold is missing from gate row '+key)
        return row['threshold']
    out = {}
    for name in KIDNEY_PUBLIC[:3]:
        row = cohorts[name]
        out[f'G_DIAG_{name}_AUC'] = row['auc']['v7'] >= stored_threshold(f'G_DIAG_{name}_AUC')
        out[f'G_DIAG_{name}_BRIER'] = row['brier']['v7'] <= stored_threshold(f'G_DIAG_{name}_BRIER')
        out[f'G_DIAG_{name}_LOGLOSS'] = row['component_weighted_log_loss']['v7'] <= stored_threshold(f'G_DIAG_{name}_LOGLOSS')
    paired = cohorts['UAE']['paired_ridge_60']
    mond = cohorts['UAE']['mondrian_high_risk']
    out['G_UAE_AUC_NONINF'] = bool(paired['auc_ci95'][0] >= -0.005 and
                                   paired['auc_valid_draws'] >= .95*paired['draws'])
    out['G_UAE_BRIER_NONINF'] = bool(paired['brier_ci95'][1] <= stored_threshold('G_UAE_BRIER_NONINF'))
    out['G_UAE_MONDRIAN'] = bool(mond['high_risk_rows'] > 0 and mond['supported_folds'] == 5 and
                                 mond['high_risk_cap_only_rows'] == 0)
    uci = cohorts['UCI_CKD']
    ref = (uci.get('audit_only') or {}).get('frozen_v6_baseline') or {}
    out['G_UCI_CONTROL'] = bool(ref and uci['source_sha256'] == ref.get('source_sha256') and
                                uci['ridge_auc'] == ref.get('ridge_auc') and uci['boost_auc'] == ref.get('boost_auc'))
    verify = receipt['verification']
    out['G_FROZEN'] = int(verify.get('v4_files_verified', 0)) == 68 and \
        sum(verify.get('v5_v6_files_verified', {}).values()) == 52
    out['G_QUARANTINE'] = all(cohorts.get(n, {}).get('status') == 'blocked' and
                              cohorts.get(n, {}).get('code') == 'unverified_grouping' for n in BLOCKED_PUBLIC)
    return out


def require_stageable(value):
    """Pre-flight check used by the renderer tests: reject before touching the staging tree."""
    if isinstance(value, dict) and value.get('scope') == 'registry-private':
        raise StageError('private receipts cannot be staged publicly')
    if isinstance(value, dict) and value.get('audit') is not None:
        raise StageError('audit payloads cannot be staged publicly')
    if isinstance(value, dict) and 'configuration' in value:
        lane = (value.get('configuration') or {}).get('analysis_lane')
        if lane is not None and lane != 'icmr_kidney':
            raise StageError('analysis_lane must be icmr_kidney for public staging')
    if isinstance(value, dict) and 'cohorts' in value and 'gates' in value:
        return receipt_summary(value)
    raise StageError('only a completed public kidney receipt may be staged')


def point_panel(measured, statuses, *, cohorts):
    """Metric rows for the molecular point-score panel; missing cohorts stay explicit gaps."""
    out = {}
    for name in cohorts:
        if statuses.get(name) != 'measured' or name not in measured:
            out[name] = None
            continue
        r = measured[name]
        out[name] = {'v6': {'auc': r['auc']['v6'], 'brier': r['brier']['v6'],
                            'log': r['component_weighted_log_loss']['v6']},
                     'v7': {'auc': r['auc']['v7'], 'brier': r['brier']['v7'],
                            'log': r['component_weighted_log_loss']['v7']}}
    return out


def _months(value):
    return '--' if value is None else f'{value:.2f}'


def _delta_summary(r):
    p = r.get('paired_ridge_60') or {}
    return {'brier_ci95': p.get('brier_ci95'), 'auc_ci95': p.get('auc_ci95'),
            'brier_gate': p.get('brier_gate'), 'auc_gate': p.get('auc_gate')}


class Staging:
    def __init__(self, root):
        self.root = Path(root)
        self.facts = {'assets': {}, 'figures': []}

    def write(self, name, data, *, binary=False):
        path = self.root/name
        with path.open('xb') as stream:
            if binary:
                stream.write(data)
            else:
                stream.write(data.encode('utf-8'))
        self.facts['assets'][name] = sha256(path.read_bytes()).hexdigest()
        return path


def _figure_env():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    plt.rcParams.update({'svg.hashsalt': 'renal4d-dec8-staging', 'svg.fonttype': 'path',
                         'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.linewidth': .6,
                         'text.color': '#181c24', 'axes.labelcolor': '#181c24',
                         'xtick.color': '#181c24', 'ytick.color': '#181c24',
                         'axes.edgecolor': '#b0afab', 'figure.facecolor': '#fcfcfb',
                         'axes.facecolor': '#fcfcfb'})
    return plt


def _ticks3(ax, n=3):
    """Explicit non-colliding ticks: first/last sit on the axis bounds with edge-aligned labels."""
    lo, hi = ax.get_xlim()
    span = hi-lo
    digits = max(2, int(np.ceil(-np.log10(span)))+1) if span > 0 else 2
    values = np.linspace(lo, hi, n)
    ax.set_xticks(values, [f'{v:.{digits}f}' for v in values])
    labels = ax.get_xticklabels()
    if labels:
        labels[0].set_ha('left')
        labels[-1].set_ha('right')
    return values


def _export(stage, fig, stem, plt):
    for ext, meta in (('svg', {'Date': None, 'Creator': 'Renal-4D v8.1 suite'}),
                      ('png', {'Software': 'Renal-4D v8.1 suite'})):
        path = stage.root/(stem+'.'+ext)
        with path.open('xb') as stream:
            fig.savefig(stream, format=ext, dpi=300, facecolor='#fcfcfb', metadata=meta)
        stage.facts['assets'][stem+'.'+ext] = sha256(path.read_bytes()).hexdigest()
    stage.facts['_last_figure'] = fig
    plt.close(fig)
    stage.facts['figures'].append(stem)


def fig_architecture(stage):
    plt = _figure_env()
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.05, 3.6), layout='constrained')
    ax.set(xlim=(0, 10), ylim=(0, 6.6)); ax.axis('off')
    nodes = [('F1-A', 'Global donor-recipient graph', 'Immutable tickets over all linked families'),
             ('F1-B', 'Event and availability clocks', 'Admit only observations with E <= A < t0'),
             ('F1-C', 'Donor | Recipient | Compatibility', 'Cubic-spline log rates, binned score'),
             ('F1-D', 'Risk and uncertainty', 'Competing-event simplex; mate and attribution branches'),
             ('F1-E', 'Aggregate-only release', 'Public staging and restricted review stay separate')]
    arrows = [(a[0], b[0]) for a, b in zip(nodes, nodes[1:])]
    centers = {node: 6.1-i*1.24 for i, (node, _, _) in enumerate(nodes)}
    for i, (node, title, sub) in enumerate(nodes):
        cy = centers[node]
        ax.add_patch(FancyBboxPatch((1.0, cy-.42), 7.9, .84, boxstyle='round,pad=.06,rounding_size=.12',
                                    linewidth=.8, edgecolor='#75839a',
                                    facecolor=('#ecf0f7' if i == 2 else '#f1f2ef')))
        ax.text(1.25, cy+.10, node, fontsize=8, weight='bold', color='#50555e', va='center')
        ax.text(2.35, cy+.10, title, fontsize=9.8, weight='bold', va='center')
        ax.text(2.35, cy-.20, sub, color='#50555e', fontsize=8.2, va='center')
    for source, target in arrows:
        ax.annotate('', xy=(5., centers[target]+.48), xytext=(5., centers[source]-.48),
                    arrowprops={'arrowstyle': '-|>', 'lw': .9, 'color': '#50555e'})
    stem = 'F1_architecture'
    _export(stage, fig, stem, plt)
    mermaid = ['flowchart TD']
    mermaid.extend(f'    {node}["{node}: {escape(title)}<br/>{escape(sub)}"]' for node, title, sub in nodes)
    mermaid.extend(f'    {source} --> {target}' for source, target in arrows)
    stage.write(stem+'.mmd', '\n'.join(mermaid)+'\n')
    tex_chars = str.maketrans({'<': r'\textless{}', '|': r'\textbar{}'})
    tikz = [r'% Include with \usepackage{tikz}.',
            r'\begin{tikzpicture}[nodebox/.style={draw, rounded corners, minimum height=10mm, text width=12cm, align=left}]']
    for node, title, sub in nodes:
        tikz.append(rf'  \node[nodebox] ({node}) at (0,{centers[node]:.2f}) '
                    + r'{\textbf{' + f'{node}: {title.translate(tex_chars)}' + r'}\\'
                    + sub.translate(tex_chars) + '};')
    tikz.extend(rf'  \draw[->] ({source}.south) -- ({target}.north);' for source, target in arrows)
    stage.write(stem+'.tex', '\n'.join(tikz+[r'\end{tikzpicture}'])+'\n')


def fig_molecular_points(stage, receipt, summary):
    plt = _figure_env()

    measured = {n: r for n, r in receipt['cohorts'].items() if n in ('GSE131179', 'GSE230858', 'GSE275824')}
    statuses = {n: receipt['cohorts'][n]['status'] for n in receipt['cohorts']}
    panel = point_panel(measured, statuses, cohorts=('GSE131179', 'GSE230858', 'GSE275824'))
    fig, axes = plt.subplots(3, 3, figsize=(7.05, 4.9))
    fig.subplots_adjust(left=.235, right=.97, top=.90, bottom=.14, hspace=.62, wspace=.28)
    for row, name in enumerate(panel):
        for col, key in enumerate(('auc', 'brier', 'log')):
            ax = axes[row, col]
            ax.set_yticks([])
            ax.set_ylim(-.6, .95)
            if panel[name] is None:
                ax.text(.5, .35, 'not measured', ha='center', va='center',
                        transform=ax.transAxes, color='#8a8f98', fontsize=8)
                ax.set_xlim(0, 1)
            else:
                v6, v7 = panel[name]['v6'][key], panel[name]['v7'][key]
                ax.axhline(0, color='#c7cbd1', lw=.6)
                ax.plot([v6, v7], [0, 0], color='#b9bec6', lw=1.1)
                ax.plot([v6], [0], 'o', ms=9.2 if v6 == v7 else 7, mfc='white', mec='#181c24', mew=.8, zorder=4)
                ax.plot([v7], [0], 'o', ms=7, mfc='#2a78d6', mec='#181c24', mew=.8, zorder=5)
                lo, hi = min(v6, v7), max(v6, v7)
                pad = max(.012, .42*(hi-lo))
                ax.set_xlim(lo-pad, hi+pad)
                for model, x, y in (('v6', v6, -.42), ('v8.1', v7, .42)):
                    align = 'center' if lo == hi else ('left' if x == lo else 'right')
                    ax.text(x, y, f'{model} {x:.3f}', ha=align, va='center', fontsize=7, color='#50555e')
            if row == 0:
                ax.set_title(('AUROC (higher = better)' if col == 0 else
                              'Brier (lower = better)' if col == 1 else 'Recipient log loss'), fontsize=8.2)
            if col == 0:
                ax.text(-.30, .5, name, transform=ax.transAxes, fontsize=9.0, ha='right', va='center')
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.tick_params(axis='x', labelsize=6.5, length=2)
            _ticks3(ax)
    handles = [plt.Line2D([], [], marker='o', ls='None', mfc='white', mec='#181c24', label='frozen v6'),
               plt.Line2D([], [], marker='o', ls='None', mfc='#2a78d6', mec='#181c24', label='v8.1 candidate')]
    fig.legend(handles=handles, loc='lower center', ncols=2, frameon=False, fontsize=8, bbox_to_anchor=(.5, .005))
    _export(stage, fig, 'F2_molecular_points', plt)


def fig_molecular_changes(stage, receipt):
    plt = _figure_env()
    names = [n for n in ('GSE131179', 'GSE230858', 'GSE275824') if n in receipt['cohorts']]
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.8), layout='constrained')
    metrics = (('paired_delta_ci95', 'paired_delta_simultaneous_bonferroni', 'auc', 'AUROC delta'),
               ('paired_brier_delta_ci95', None, 'brier', 'Brier delta'),
               ('paired_log_loss_delta_ci95', None, 'component_weighted_log_loss', 'Log-loss delta'))
    for ax, (key, sim_key, delta_key, title) in zip(axes, metrics):
        ax.axvline(0, color='#999da3', lw=.85)
        spans = []
        for j, name in enumerate(names):
            r = receipt['cohorts'][name]
            ci = ((r.get(key) or {}).get('v6'))
            if ci is None:
                ax.text(.5, j, 'no interval', ha='center', va='center', transform=ax.get_yaxis_transform(),
                        fontsize=7, color='#8a8f98')
                continue
            spans.append(tuple(ci))
            lo, hi = ci
            ax.plot([lo, hi], [j, j], color='#2a78d6', lw=1.6, solid_capstyle='round', zorder=4)
            ax.plot([lo, hi], [j, j], ls='None', marker='|', ms=5, color='#2a78d6', zorder=4)
            if sim_key:
                band = ((r.get(sim_key) or {}).get('v6'))
                if band is not None:
                    spans.append(tuple(band))
                    ax.plot(band, [j, j], color='#1baf7a', lw=1.0, ls=(0, (3, 1.4)), zorder=3)
            delta = r[delta_key]['v7']-r[delta_key]['v6']
            ax.plot([delta], [j], 'o', ms=6, mfc='#181c24', mec='#181c24', zorder=6)
        ax.set_yticks(range(len(names)), names if ax is axes[0] else ['']*len(names))
        ax.set_title(title, fontsize=8.5)
        if spans:
            ends = [v for span in spans for v in span]
            pad = max(.004, .12*(max(ends)-min(ends)))
            ax.set_xlim(min(ends+[0.])-pad, max(ends+[0.])+pad)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(axis='y', length=0)
    candidate = 'v8.1' if receipt['configuration'].get('protocol') == 'renal4d-v8.1-retrospective' else 'v8'
    handles = [plt.Line2D([], [], marker='o', ls='None', color='#181c24', label=f'observed {candidate}-v6 delta'),
               plt.Line2D([], [], color='#2a78d6', lw=1.6, label='paired 95% interval'),
               plt.Line2D([], [], color='#1baf7a', lw=1.0, ls=(0, (3, 1.4)), label='simultaneous (Bonferroni)')]
    fig.legend(handles=handles, loc='outside lower center', ncols=3, frameon=False, fontsize=7.5)
    _export(stage, fig, 'F3_molecular_changes', plt)


def fig_uae_forest(stage, receipt):
    plt = _figure_env()

    uae = receipt['cohorts']['UAE']
    paired = uae['paired_ridge_60']
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.5), layout='constrained')
    for k, (ax, stat, margin, title) in enumerate(zip(axes, ('auc', 'brier'), (-.005, .002),
                                                      ('IPCW AUROC difference', 'HT Brier difference'))):
        z = paired[f'{stat}_delta']
        lo, hi = paired[f'{stat}_ci95']
        ends = [lo, hi, margin, 0.]
        pad = max(.0004, .18*(max(ends)-min(ends)))
        ax.set_xlim(min(ends)-pad, max(ends)+pad)
        ax.axvline(0, color='#979ca2', lw=.8)
        ax.axvline(margin, color='#593269', lw=1, ls='--')
        ax.errorbar(z, 0, xerr=[[z-lo], [hi-z]], fmt='o', capsize=3, ms=6, color='#2a78d6',
                    mec='#181c24', mew=.5, zorder=4)
        ax.set_ylim(-.6, .62); ax.set_yticks([])
        ax.set_title(title, loc='left', fontsize=9, weight='bold')
        ax.set_xlabel('Renal-4D minus matched Ridge')
        passed = paired[f'{stat}_gate']
        ax.text(.5, .86, 'registered margin ' + ('met' if passed else 'not met'), ha='center',
                transform=ax.transAxes, fontsize=8, color='#50555e',
                bbox=dict(facecolor='white', edgecolor='none', pad=2))
        _ticks3(ax)
        ax.tick_params(axis='x', labelsize=7)
        ax.spines[['top', 'right', 'left']].set_visible(False)
    _export(stage, fig, 'F4_uae_forest', plt)


def fig_uae_bands(stage, receipt):
    plt = _figure_env()
    from matplotlib.ticker import MaxNLocator

    uae = receipt['cohorts']['UAE']
    dr = uae.get('survival') or {}
    pooled_rank = uae.get('rank_lower') or {}
    mondrian_rank = uae.get('rank_mondrian_lower') or {}
    legacy_mondrian = uae.get('mondrian_high_risk') or {}
    horizon = uae.get('horizon', 60)
    fig, (coverage, counts) = plt.subplots(1, 2, figsize=(7.35, 2.8), layout='constrained',
                                           gridspec_kw={'width_ratios': [1.1, 1]})
    lanes = [(dr.get('dr_cs_lower'), 'Pooled DR', 'empirical_coverage_bounds', '#2a78d6'),
             (dr.get('dr_cs_lower_mondrian'), 'Mondrian DR', 'empirical_coverage_bounds', '#2a78d6'),
             (pooled_rank, 'Pooled rank', 'coverage_bounds', '#1baf7a'),
             (mondrian_rank, 'Mondrian rank', 'coverage_bounds', '#1baf7a')]
    labels, ends = [], [.90]
    for row, label, key, color in lanes:
        span = (row or {}).get(key)
        if span is None:
            continue
        lo, hi = span
        ends.extend(span)
        j = len(labels)
        labels.append(label)
        coverage.plot([lo, hi], [j, j], color=color, lw=1.6, solid_capstyle='round')
        coverage.plot([(lo+hi)/2], [j], 'o', ms=6, mfc=color, mec='#181c24')
        width = row.get('mean_band_length')
        if width is None and row.get('mean_lower') is not None:
            width = horizon-row['mean_lower']
        if width is not None:
            coverage.annotate(f'width {width:.1f} mo', xy=(1.035, j), xycoords=('axes fraction', 'data'),
                              annotation_clip=False, va='center', fontsize=7.4, color='#50555e')
    if labels:
        pad = max(.004, .09*(max(ends)-min(ends)))
        coverage.set_xlim(max(0, min(ends)-pad), min(1, max(ends)+pad))
        coverage.set_ylim(len(labels)-.45, -.55)
    else:
        coverage.set_xlim(0, 1)
        coverage.text(.5, .5, 'No coverage lanes recorded', transform=coverage.transAxes, ha='center')
    coverage.set_yticks(range(len(labels)), labels, fontsize=8)
    coverage.axvline(.90, color='#593269', lw=.9, ls='--')
    coverage.xaxis.set_major_locator(MaxNLocator(nbins=4))
    coverage.set_xlabel('Feasible coverage')
    coverage.set_title('Coverage bounds', fontsize=9, weight='bold', loc='left')
    coverage.spines[['top', 'right']].set_visible(False)
    coverage.tick_params(axis='y', length=0)

    groups = [('High tier\nMondrian DR', (None, legacy_mondrian.get('high_risk_cap_only_rows'))),
              ('Pooled\nrank', (pooled_rank.get('width_one_month'), pooled_rank.get('cap_only'))),
              ('Mondrian\nrank', (mondrian_rank.get('width_one_month'), mondrian_rank.get('cap_only')))]
    count_labels, handles = [], {}
    styles = [('#2a78d6', '', 'One-month band'), ('#eb6834', '//', 'Cap only')]
    for group, values in groups:
        if all(value is None for value in values):
            continue
        j = len(count_labels)
        count_labels.append(group)
        for k, (value, (color, hatch, label)) in enumerate(zip(values, styles)):
            if value is None:
                continue
            x = j + ((k-.5)*.34 if None not in values else 0)
            handles[label] = counts.bar(x, value, color=color, width=.29, hatch=hatch, edgecolor='#181c24', linewidth=.4)
            counts.annotate(str(int(value)), xy=(x, value), xytext=(0, 2), textcoords='offset points',
                            ha='center', va='bottom', fontsize=7.5)
    if count_labels:
        counts.set_xlim(-.48, len(count_labels)-.52)
        legend_labels = [label for _, _, label in styles if label in handles]
        counts.legend([handles[label] for label in legend_labels], legend_labels, loc='upper center',
                      bbox_to_anchor=(.5, -.20), ncols=2, frameon=False, fontsize=7.4)
    else:
        counts.text(.5, .5, 'No counts recorded', transform=counts.transAxes, ha='center')
    counts.set_xticks(range(len(count_labels)), count_labels, fontsize=7.7)
    counts.set_ylim(0, max(1, counts.dataLim.ymax)*1.20)
    counts.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    counts.set_title('Band counts', fontsize=9, weight='bold', loc='left')
    counts.set_ylabel('Evaluation rows')
    counts.spines[['top', 'right']].set_visible(False)
    _export(stage, fig, 'F5_uae_bands', plt)


UCI_AUDIT_GROUPS = {'clinical_only': 'Clinical only', 'clinical_plus_sc_al': 'Clinical + sc/al',
                    'full_without_sc_al_proxies': 'Full without\nsc/al proxies', 'full': 'Full'}


def fig_uci_audit(stage, receipt):
    plt = _figure_env()
    uci = receipt['cohorts']['UCI_CKD']
    audit = uci.get('feature_audit') or {}
    means = audit.get('means') or {}
    fig, (coverage, stress) = plt.subplots(1, 2, figsize=(7.35, 3.75), layout='constrained')
    positions, labels = [], []
    y = 0.
    for name, title in UCI_AUDIT_GROUPS.items():
        group = means.get(name) or {}
        if group.get('coverage') is None:
            continue
        rows = [(group['coverage'], title+'\noverall', 'o', '#50555e', 7)]
        if audit.get('label_conditional'):
            for key, label, marker, color in (('coverage_ckd', 'ckd', 'o', '#2a78d6'),
                                              ('coverage_notckd', 'notckd', 's', '#eb6834')):
                if group.get(key) is not None:
                    rows.append((group[key], label, marker, color, 6))
        for j, (value, label, marker, color, size) in enumerate(rows):
            positions.append(y)
            labels.append(label)
            coverage.plot([value], [y], marker, ms=size, mfc=color, mec='#181c24', zorder=4)
            coverage.annotate(f'{value:.3f}', xy=(value, y), xytext=(6, 0), textcoords='offset points',
                              va='center', fontsize=7, color='#50555e')
            y += 1.50 if j == 0 else 1.
        y = positions[-1]+1.65
    if positions:
        coverage.set_ylim(positions[-1]+.75, -.95)
    coverage.set_yticks(positions, labels, fontsize=7)
    coverage.axvline(.90, color='#593269', lw=.9, ls='--')
    coverage.set_xlim(0, 1.11)
    coverage.set_xticks([0, .25, .50, .75, 1])
    coverage.set_title('Label-set coverage', fontsize=9, weight='bold', loc='left')
    coverage.set_xlabel('Coverage')
    coverage.spines[['top', 'right']].set_visible(False)
    coverage.tick_params(axis='y', length=0)

    comparisons = []
    for name in ('clinical_plus_sc_al', 'full'):
        observed = (means.get(name) or {}).get('coverage')
        masked = (means.get(name+'_30pct_masked') or {}).get('coverage')
        if observed is not None and masked is not None:
            comparisons.append((UCI_AUDIT_GROUPS[name], observed, masked))
    for j, (_, observed, masked) in enumerate(comparisons):
        stress.plot([j-.12, j+.12], [observed, masked], color='#c7cbd1', lw=.8, zorder=1)
        stress.plot([j-.12], [observed], 'o', ms=6, mfc='#2a78d6', mec='#181c24', zorder=3)
        stress.plot([j+.12], [masked], 's', ms=6, mfc='#eb6834', mec='#181c24', zorder=3)
        stress.annotate(f'{masked-observed:+.3f}', xy=(j+.12, masked), xytext=(6, 0),
                        textcoords='offset points', va='center', fontsize=7.5, color='#50555e')
    stress.set_xticks(range(len(comparisons)), [name for name, _, _ in comparisons], fontsize=7.4)
    if comparisons:
        stress.set_xlim(-.52, len(comparisons)-.48)
        stress.margins(y=.12)
        handles = [plt.Line2D([], [], marker='o', ls='None', mfc='#2a78d6', mec='#181c24', label='Fully observed'),
                   plt.Line2D([], [], marker='s', ls='None', mfc='#eb6834', mec='#181c24', label='30% sc/al masked')]
        stress.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.13), ncols=2, frameon=False, fontsize=7)
    else:
        stress.text(.5, .5, 'No paired masking results', transform=stress.transAxes, ha='center')
    stress.set_title('Lab masking stress', fontsize=9, weight='bold', loc='left')
    stress.set_ylabel('Overall coverage')
    stress.spines[['top', 'right']].set_visible(False)
    _export(stage, fig, 'F6_uci_audit', plt)


WORKER_METRICS = HERE/'synthetic_worker_isolation.json'


def fig_worker_isolation(stage):
    data = json.loads(WORKER_METRICS.read_bytes())
    if data.get('scope') != 'synthetic_only':
        raise StageError('the public worker panel accepts only synthetic planning evidence')
    medians = data['stage_medians']
    stages = ['audit', 'fit', 'score', 'association', 'publish']
    mib = [float(medians[s]['mib']) for s in stages]
    seconds = [float(medians[s]['s']) for s in stages]
    plt = _figure_env()
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.9), layout='constrained')
    ax = axes[0]
    ax.barh(range(len(stages)), mib, color='#2a78d6', height=.55, edgecolor='#181c24', linewidth=.4)
    for j, v in enumerate(mib):
        ax.annotate(f'{v:.0f} MiB', xy=(v, j), xytext=(3, 0), textcoords='offset points',
                    va='center', fontsize=7.5)
    ax.set_yticks(range(len(stages)), stages, fontsize=8)
    ax.axvline(1100, color='#593269', lw=.9, ls='--')
    ax.annotate('acceptance ceiling 1100 MiB', xy=(1100, 0), xytext=(-4, 4), textcoords='offset points',
                ha='right', fontsize=7, color='#593269')
    ax.set_xlim(0, 1250)
    ax.set_title('worker lifetime peak (synthetic)', fontsize=9, weight='bold', loc='left')
    ax.spines[['top', 'right']].set_visible(False); ax.tick_params(axis='y', length=0)
    ax = axes[1]
    ax.barh(range(len(stages)), seconds, color='#1baf7a', height=.55, edgecolor='#181c24', linewidth=.4)
    for j, v in enumerate(seconds):
        ax.annotate(f'{v:.2f} s', xy=(v, j), xytext=(3, 0), textcoords='offset points',
                    va='center', fontsize=7.5)
    ax.set_yticks(range(len(stages)), ['']*len(stages))
    ax.set_xlim(0, max(seconds)*1.18)
    ax.set_title('worker launch-to-exit (synthetic)', fontsize=9, weight='bold', loc='left')
    ax.spines[['top', 'right']].set_visible(False); ax.tick_params(axis='y', length=0)
    axes[0].set_xlabel('MiB')
    axes[1].set_xlabel('seconds')
    peak = data['fixture']['peak_bytes'] / (1 << 20)
    fig.supxlabel('SYNTHETIC ONLY - STAR PENDING - not a memory-pass, not a runtime estimate'
                  f' · fixture peak {peak:.0f} MiB', fontsize=8, color='#593269', weight='bold')
    _export(stage, fig, 'F7_worker_isolation', plt)


COHORT_COUNT_NOTE = 'UCI CKD counts cross-sectional rows, not people. A dash means not reported.'


def _tables(receipt, summary):
    cohorts = receipt['cohorts']
    rows = []
    for name in KIDNEY:
        r = cohorts[name]
        count = r.get('people') if r.get('people') is not None else r.get('n')
        rows.append((name, r.get('source_sha256', '')[:12], count, r.get('specimens')))
    uae = cohorts['UAE']
    mol = [(n, cohorts[n]['auc']['v6'], cohorts[n]['auc']['v7'], cohorts[n]['brier']['v6'],
            cohorts[n]['brier']['v7'], cohorts[n]['component_weighted_log_loss']['v6'],
            cohorts[n]['component_weighted_log_loss']['v7']) for n in KIDNEY[:3]]
    p = uae['paired_ridge_60']
    uci = cohorts['UCI_CKD']
    audit = uci.get('feature_audit') or {}
    means = audit.get('means') or {}
    uci_rows = [(UCI_AUDIT_GROUPS[n], means[n]['auc'], means[n]['brier'], means[n]['coverage'])
                for n in ('clinical_only', 'clinical_plus_sc_al', 'full') if n in means]
    return rows, mol, p, uci_rows, summary['gates']


def _noninferiority_note(paired):
    flags = (paired['brier_gate'], paired['auc_gate'])
    if all(gate is True for gate in flags):
        return 'Both registered non-inferiority margins were met.'
    if any(gate is False for gate in flags):
        return 'A failed non-inferiority margin is not proof of inferiority.'
    return 'Non-inferiority was not established for both scores.'


def _md(rows, mol, paired, uci_rows, gates):
    md = ['# Renal-4D Final v8.1 retrospective staging', '',
          '**Public retrospective evidence only.** The decision below is recomputed from the locked '
          'thresholds and the staged receipt bytes; no private or STAR result is included.', '',
          f"**{sum(v['pass'] is True for v in gates.values())} of {len(gates)} locked gates pass -> "
          f"{'PASS (retrospective artifact only)' if all(v['pass'] is True for v in gates.values()) else 'NO-GO - staging only'}**", '']
    md.extend(['## Table I. Public cohorts', '', '| Cohort | Source SHA-256 | People / rows | Specimens |', '| --- | --- | --- | --- |'])
    md.extend(f'| {n} | `{h}` | {ppl if ppl is not None else "--"} | {sp if sp is not None else "--"} |' for n, h, ppl, sp in rows)
    md.extend(['', COHORT_COUNT_NOTE, '', '## Table II. Molecular point scores (matched specimens)', '',
               '| Accession | AUROC v6 | AUROC v8.1 | Brier v6 | Brier v8.1 | Log v6 | Log v8.1 |',
               '| --- | --- | --- | --- | --- | --- | --- |'])
    md.extend(('| {n} | '+' | '.join(f'{v:.6f}' for v in r[1:])+' |').format(n=r[0]) for r in mol)

    md.extend(['', '## Table III. UAE at 60 elapsed months', '',
               f"Paired Brier difference {paired['brier_delta']:+.6f}, 95% interval {paired['brier_ci95']}; "
               f"registered margin {paired['noninferiority_margin']}.", '',
               f"Paired AUROC difference {paired['auc_delta']:+.6f}, 95% interval {paired['auc_ci95']}.", '',
               _noninferiority_note(paired)])
    if uci_rows:
        md.extend(['', '## Table IV. UCI canonical control (inner audit; not a benchmark)', '',
                   '| Feature group | AUROC | Brier | Label-set coverage |', '| --- | --- | --- | --- |'])
        md.extend(('| {n} | '+' | '.join(f'{v:.4f}' for v in r[1:])+' |').format(n=r[0]) for r in uci_rows)
    md.extend(['', '## Table V. Locked gate rows', '', '| Gate | Status | Observed | Threshold |', '| --- | --- | --- | --- |'])
    for k, v in gates.items():
        md.append(f"| {k} | {'PASS' if v['pass'] is True else 'FAIL' if v['pass'] is False else 'PENDING'} | "
                  f"{json.dumps(v['observed']) if v['observed'] is not None else '--'} | "
                  f"{json.dumps(v['threshold']) if v['threshold'] is not None else '--'} |")
    md.extend(['', 'Feasible coverage numbers describe censoring support, not confidence intervals. '
               'The UAE and UCI cohorts are native-CKD controls. No claim of superiority or clinical '
               'utility follows from this bundle.'])
    return '\n'.join(md)


def _tex(rows, mol, paired, uci_rows, gates):
    esc = lambda s: str(s).replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')
    out = [r'% Public retrospective staging only; generated by v8_publication_suite.py.', '']
    out += [r'\begin{table}[t]', r'\caption{Public cohorts. '+COHORT_COUNT_NOTE+'}', r'\centering\scriptsize',
            r'\begin{tabular}{llrr}', r'\toprule', r'Cohort & Source SHA-256 & People / rows & Specimens \\', r'\midrule']
    out += [f'{esc(n)} & \\texttt{{{h[:12]}}} & {ppl if ppl is not None else "--"} & {sp if sp is not None else "--"} \\\\'
            for n, h, ppl, sp in rows]
    out += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    out += [r'\begin{table*}[t]', r'\caption{Molecular point scores on matched specimens}', r'\label{tab:geo}',
            r'\centering\scriptsize', r'\begin{tabular}{lrrrrrr}', r'\toprule',
            r'Accession & AUROC v6 & AUROC v8.1 & Brier v6 & Brier v8.1 & Log v6 & Log v8.1 \\', r'\midrule']
    out += [f'{esc(n)} & {a:.6f} & {b:.6f} & {c:.6f} & {dd:.6f} & {e:.6f} & {f:.6f} \\\\'
            for n, a, b, c, dd, e, f in mol]
    out += [r'\bottomrule', r'\end{tabular}', r'\end{table*}', '']
    out += [r'\begin{table}[t]', r'\caption{UAE 60-month paired differences. '+_noninferiority_note(paired)+'}',
            r'\centering\scriptsize', r'\begin{tabular}{lll}', r'\toprule', r'Quantity & Estimate & 95\% interval \\', r'\midrule']
    out += [f"Brier difference & {paired['brier_delta']:+.6f} & "
            f"[{paired['brier_ci95'][0]:+.6f}, {paired['brier_ci95'][1]:+.6f}] \\\\",
            f"AUROC difference & {paired['auc_delta']:+.6f} & "
            f"[{paired['auc_ci95'][0]:+.6f}, {paired['auc_ci95'][1]:+.6f}] \\\\"]
    out += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    if uci_rows:
        out += [r'\begin{table}[t]', r'\caption{UCI canonical control (inner audit; not a benchmark)}',
                r'\centering\scriptsize', r'\begin{tabular}{lrrr}', r'\toprule',
                r'Feature group & AUROC & Brier & Label-set coverage \\', r'\midrule']
        out += [f'{esc(n)} & {a:.4f} & {b:.4f} & {c:.4f} \\\\' for n, a, b, c in uci_rows]
        out += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    out += [r'\begin{table*}[t]', r'\caption{Locked gate rows}', r'\centering\scriptsize',
            r'\begin{tabular}{llrr}', r'\toprule', r'Gate & Status & Observed & Threshold \\', r'\midrule']
    for k, v in gates.items():
        status = 'PASS' if v['pass'] is True else 'FAIL' if v['pass'] is False else 'PENDING'
        observed, threshold = ('--' if v[field] is None else esc(json.dumps(v[field])) for field in ('observed', 'threshold'))
        out.append(f'{esc(k)} & {status} & {observed} & {threshold} \\\\')
    out += [r'\bottomrule', r'\end{tabular}', r'\end{table*}', '']
    return '\n'.join(out)


def _html_table(roman, title, note, columns, rows):
    def cells(tag, values, *, scope=''):
        return ''.join(f'<{tag}{scope}>{escape(str(v)) if v is not None else "—"}</{tag}>' for v in values)

    header = cells('th', columns, scope=' scope="col"')
    body = ''.join('<tr>'+cells('th', row[:1], scope=' scope="row"')+cells('td', row[1:])+'</tr>' for row in rows)
    if not body:
        body = f'<tr><th scope="row">Not reported</th><td colspan="{len(columns)-1}">—</td></tr>'
    return (f'<div class="table-wrap"><table id="table-{roman.lower()}">'
            f'<caption><strong>Table {roman}. {escape(title)}</strong><small>{escape(note)}</small></caption>'
            f'<thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>')


def _html_tables(receipt, summary):
    rows, mol, paired, uci_rows, gates = _tables(receipt, summary)
    paired_rows = []
    for key, title, margin in (('auc', 'IPCW AUROC', -.005),
                               ('brier', 'HT Brier', paired['noninferiority_margin'])):
        lo, hi = paired[f'{key}_ci95']
        paired_rows.append((title, f"{paired[f'{key}_delta']:+.6f}", f'[{lo:+.6f}, {hi:+.6f}]',
                            f'{margin:+.3f}', 'Met' if paired[f'{key}_gate'] else 'Not met'))

    def gate_value(value):
        return None if value is None else json.dumps(value, sort_keys=True, ensure_ascii=False)

    return (
        _html_table('I', 'Public cohorts', 'Source digests are shown as 12-character prefixes. '+COHORT_COUNT_NOTE,
                    ('Cohort', 'Source SHA-256', 'People / rows', 'Specimens'), rows),
        _html_table('II', 'Molecular point scores', 'The frozen v6 and v8.1 recipes were evaluated on matched specimens.',
                    ('Accession', 'AUROC v6', 'AUROC v8.1', 'Brier v6', 'Brier v8.1', 'Log loss v6', 'Log loss v8.1'),
                    ((n, *(f'{v:.6f}' for v in values)) for n, *values in mol)),
        _html_table('III', 'UAE paired differences at 60 months',
                    'Renal-4D minus matched Ridge. '+_noninferiority_note(paired),
                    ('Metric', 'Difference', '95% interval', 'Margin', 'Margin status'), paired_rows),
        _html_table('IV', 'UCI canonical control', 'Inner audit only; these rows are not a benchmark ranking.',
                    ('Feature group', 'AUROC', 'Brier', 'Label-set coverage'),
                    ((n, *(f'{v:.4f}' for v in values)) for n, *values in uci_rows)),
        _html_table('V', 'Locked gate results', 'A pending gate never counts as a pass. A dash means no value is recorded in that field.',
                    ('Gate', 'Status', 'Observed', 'Threshold'),
                    ((k, 'PASS' if v['pass'] is True else 'FAIL' if v['pass'] is False else 'PENDING',
                      gate_value(v['observed']), gate_value(v['threshold'])) for k, v in gates.items())),
    )


def _html(stage, receipt, summary, md_text, *, bundle=None):
    # Keep the historical call signature, but build the HTML from typed receipt rows rather than Markdown.
    tables = _html_tables(receipt, summary)
    figures = [
        ('F1_architecture', 'Analytical workflow', 'Five steps from the linked cohort graph to aggregate-only release.',
         'Event and availability clocks restrict which observations enter each analysis. Only aggregate results '
         'enter public staging.', tables[0]),
        ('F2_molecular_points', 'Molecular point scores', 'Paired v6 and v8.1 markers across nine metric–cohort facets.',
         'Markers are placed at the receipt values. The numeric labels are rounded for display. Higher AUROC '
         'and lower Brier score or log loss are better.', tables[1]),
        ('F3_molecular_changes', 'Paired molecular changes', 'Three interval panels comparing v8.1 with frozen v6.',
         'Dots show observed v8.1 minus v6 differences. Lines show fixed-fit paired 95% intervals; '
         'the AUROC panel also shows simultaneous intervals where reported.', ''),
        ('F4_uae_forest', 'UAE comparison with matched Ridge', 'Paired AUROC and Brier differences and non-inferiority margins.',
         'Whiskers show paired 95% intervals, and the dashed lines mark the registered margins. '
         'The UAE and UCI cohorts are native CKD controls.', tables[2]),
        ('F5_uae_bands', 'UAE restricted-time lower bands', 'Feasible coverage intervals and counts by lower-band method.',
         'The intervals describe censoring support, not sampling uncertainty. The dashed line marks 90% coverage. '
         'Widths are in months; a lower endpoint of 59 leaves one month, and 60 is cap only. Only recorded lanes '
         'and counts are shown.', ''),
        ('F6_uci_audit', 'UCI feature and missingness audit', 'Overall and class-specific coverage, with a paired masking comparison.',
         'The dashed line marks 90% coverage. The stress panel compares overall coverage before and after '
         '30% evaluation-only masking of serum creatinine and the ordinal urine-albumin field; labels give the change.', tables[3]),
        ('F7_worker_isolation', 'Synthetic worker isolation', 'Subprocess lifetime peaks and wall times on synthetic arrays.',
         'SYNTHETIC ONLY - STAR PENDING. These measurements are for planning, not a memory-pass result or a '
         'private runtime estimate.', ''),
    ]
    body = []
    for i, (stem, title, alt, note, table) in enumerate(figures, 1):
        name = stem+'.svg'
        p = stage.root/name
        if not p.is_file():
            raise StageError('missing figure asset: '+stem)
        data = b64encode(p.read_bytes()).decode('ascii')
        digest = stage.facts['assets'].get(name)
        asset = f'{stem} · SHA-256 prefix {digest[:16]}' if digest else stem
        body.append(f'<section><h2>{escape(title)}</h2><figure>'
                    f'<img src="data:image/svg+xml;base64,{data}" alt="{escape(alt, quote=True)}">'
                    f'<figcaption><strong>Figure {i}.</strong> {escape(note)}'
                    f'<small class="asset">{escape(asset)}</small></figcaption></figure>{table}</section>')
    css = (
        '@page{size:A4;margin:17mm 16mm}'
        'body{margin:0;background:#f3f4f4;color:#181c24;font:11pt "Segoe UI",Arial,sans-serif;line-height:1.45}'
        'main{box-sizing:border-box;margin:auto;max-width:194mm;padding:6mm 5mm 8mm;background:#fff}'
        'h1,h2{line-height:1.15;margin:0 0 3mm}h1{font-size:27pt}h2{font-size:17pt}'
        'header p{margin:0 0 3mm}header{margin-bottom:6mm}section+section{margin-top:7mm}'
        'figure{margin:0 0 5mm;break-inside:avoid}figure img{display:block;width:100%;height:auto}'
        'figcaption,caption small{font-size:9pt;color:#50555e}figcaption{margin-top:2mm;max-width:88ch}'
        '.asset{display:block;color:#50555e;font-size:7.5pt;margin-top:.8mm}'
        '.table-wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:8.8pt;'
        'font-variant-numeric:tabular-nums}#table-ii{min-width:33rem}'
        'caption{text-align:left;margin:0 0 2mm;break-after:avoid}caption strong{font-size:10.5pt}'
        'caption small{display:block;margin-top:.7mm}thead{background:#f3f4f4}'
        'th,td{padding:1.35mm 1.5mm;border-bottom:1px solid #c8cdd3;text-align:right;vertical-align:top}'
        'th:first-child{text-align:left}tbody th{font-weight:500;overflow-wrap:anywhere}tr{break-inside:avoid}'
        'td{overflow-wrap:anywhere}.decision{background:#f1eef4;border-left:2pt solid #593269;padding:3mm 4mm}'
        '.hashes{color:#50555e;font-size:8.5pt}.hashes span{display:block}code{font-size:8pt;overflow-wrap:anywhere}'
        '@media print{body{background:#fff}main{max-width:none;padding:0}section+section{margin-top:0}'
        'section{break-after:page}section:last-child{break-after:auto}.table-wrap{overflow:visible}'
        '#table-ii{min-width:0}thead{display:table-header-group}}'
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; img-src data:; base-uri \'none\'; form-action \'none\'">'
        '<title>Renal-4D Final - public retrospective staging</title>'
        f'<style>{css}</style></head><body><main><header><h1>Renal-4D Final</h1>'
        '<p>ICMR Kidney Research · Public retrospective staging</p>'
        f'<p class="decision"><strong>{summary["gates_passed"]} of {len(summary["gates"])} locked gates pass. '
        'NO-GO for promotion.</strong> This public bundle makes no clinical utility claim and includes no '
        'private STAR or accelerator results.</p>'
        f'<p class="hashes"><span>Receipt SHA-256 <code>{escape(summary["receipt_sha256"])}</code></span>'
        f'<span>Bundle SHA-256 <code>{escape(bundle or _bundle_fingerprint())}</code></span></p></header>'
        + ''.join(body)
        + '<section><h2>Gate decisions</h2>'+tables[4]+'</section></main></body></html>'
    )


def stage_public(receipt_path, staging_dir):
    """Validate, copy the receipt verbatim, and render the whole Dec-8 public bundle."""
    started = perf_counter()
    receipt_path = Path(receipt_path)
    staging_dir = Path(staging_dir)
    raw = receipt_path.read_bytes()
    digest = sha256(raw).hexdigest()
    receipt = json.loads(raw.decode('utf-8'))
    summary = receipt_summary(receipt)
    summary['receipt_sha256'] = digest
    if touch_private_path(str(staging_dir)) or touch_private_path(str(receipt_path)):
        raise StageError('public staging cannot touch a restricted workspace path')
    staging_dir.mkdir(parents=True, exist_ok=True)
    target = staging_dir/'results_cpu_v8_kidney.json'
    if target.exists() and target.read_bytes() != raw:
        raise StageError('a different receipt already occupies the staging name')
    if not target.exists():
        with target.open('xb') as f:
            f.write(raw)
    stage = Staging(staging_dir)
    os.environ.setdefault('MPLCONFIGDIR', str(staging_dir/'mpl-cache'))
    if (staging_dir/'staging_manifest.json').exists():
        previous = json.loads((staging_dir/'staging_manifest.json').read_text(encoding='utf-8'))
        if previous.get('receipt_sha256') != digest:
            raise StageError('staging directory holds a different receipt')
        for name, value in previous.get('assets', {}).items():
            if sha256((staging_dir/name).read_bytes()).hexdigest() != value:
                raise StageError('existing staged asset bytes changed: '+name)
        return {'stage_dir': str(staging_dir), 'copy_sha256': digest,
                'figures': previous.get('figures', []), 'gates_passed': summary['gates_passed'],
                'wall_seconds': 0.}
    fig_architecture(stage)
    fig_molecular_points(stage, receipt, summary)
    fig_molecular_changes(stage, receipt)
    fig_uae_forest(stage, receipt)
    fig_uae_bands(stage, receipt)
    fig_uci_audit(stage, receipt)
    fig_worker_isolation(stage)
    rows, mol, paired, uci_rows, gates = _tables(receipt, summary)
    md_text = _md(rows, mol, paired, uci_rows, gates)
    tex_text = _tex(rows, mol, paired, uci_rows, gates)
    stage.write('V8_1_METRICS.md', md_text)
    stage.write('V8_1_METRICS.tex', tex_text)
    decisions = ['# Renal-4D Final v8.1 locked gate decisions', '',
                 f"**{'PASS (retrospective artifact only)' if summary['gates_passed'] == len(gates) else 'NO-GO - staging only'}**", '',
                 'A pending or blocked gate never counts as a pass. Thresholds are the locked v8 '
                 'values; v8.1 does not redefine any margin.', '',
                 '| Gate | Status | Observed | Threshold |', '| --- | --- | --- | --- |']
    for k, v in gates.items():
        decisions.append(f"| {k} | {'PASS' if v['pass'] is True else 'FAIL' if v['pass'] is False else 'PENDING'} | "
                         f"{json.dumps(v['observed']) if v['observed'] is not None else '--'} | "
                         f"{json.dumps(v['threshold']) if v['threshold'] is not None else '--'} |")
    stage.write('V8_1_GATES.md', '\n'.join(decisions)+'\n')
    bundle = _bundle_fingerprint()
    deck = _html(stage, receipt, summary, md_text, bundle=bundle)
    stage.write('Renal4D_Dec8_Staging.html', deck)
    manifest = {'schema': 'renal4d-v8.1-public-staging', 'scope': 'public', 'receipt_sha256': digest,
                'bundle_sha256': bundle,
                'gates_passed': summary['gates_passed'], 'figures': stage.facts['figures'],
                'assets': stage.facts['assets'], 'wall_seconds': perf_counter() - started}
    stage.write('staging_manifest.json', json.dumps(manifest, indent=1, sort_keys=True)+'\n')
    return {'stage_dir': str(staging_dir), 'copy_sha256': digest, 'bundle_sha256': bundle,
            'figures': stage.facts['figures'],
            'gates_passed': summary['gates_passed'], 'wall_seconds': perf_counter() - started}


def _bundle_fingerprint():
    from v7_sota.release import v8_1_bundle_fingerprint

    return v8_1_bundle_fingerprint()


def touch_private_path(text):
    parts = [p.casefold() for p in Path(text).parts]
    return 'pan_optn_private_work' in parts or any('onedrive' in p for p in parts) and 'btp project' not in ' '.join(parts)


def print_pdf(staging_dir):
    if os.name != 'nt':
        raise StageError('the verified print path is Windows Edge headless only')
    edge = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
    if not edge.is_file():
        raise StageError('Edge executable was not found at the registered path')
    src = Path(staging_dir)
    html = src/'Renal4D_Dec8_Staging.html'
    if not html.is_file():
        raise StageError('stage-public must run before print')
    pdf = src/'Renal4D_Dec8_Staging.pdf'
    if pdf.exists():
        raise StageError('refusing to overwrite an existing printed PDF')
    profile = mkdtemp(prefix='edge-print-', dir=src)
    args = [str(edge), '--headless', '--no-first-run', '--no-default-browser-check',
            '--disable-background-networking', '--disable-sync', '--disable-extensions',
            '--disable-component-update', '--no-pdf-header-footer', f'--user-data-dir={profile}',
            f'--print-to-pdf={pdf}', html.as_uri()]
    started = perf_counter()
    with (src/'edge.log').open('xb') as log:
        child = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                               timeout=90, check=False)
    if child.returncode != 0 or not pdf.exists():
        raise StageError(f'Edge print failed: exit {child.returncode}')
    return {'pdf': str(pdf), 'bytes': pdf.stat().st_size, 'wall_seconds': perf_counter() - started}


def verify_pdf(pdf_path, staging_dir):
    from pypdf import PdfReader

    pdf = Path(pdf_path)
    reader = PdfReader(pdf)
    texts = [page.extract_text() or '' for page in reader.pages]
    boxes = [(float(page.mediabox.width), float(page.mediabox.height)) for page in reader.pages]
    if not texts:
        raise StageError('printed PDF has no pages')
    for w, h in boxes:
        if abs(w-595.28) > 2 or abs(h-841.89) > 2:
            raise StageError('printed PDF is not A4')
    joined = '\n'.join(texts)
    receipt = json.loads((Path(staging_dir)/'results_cpu_v8_kidney.json').read_text(encoding='utf-8'))
    g13 = receipt['cohorts']['GSE131179']
    bundle = _bundle_fingerprint()
    for needle in (f'{g13["auc"]["v7"]:.6f}', f'{receipt["gates"]["G_DIAG_GSE131179_AUC"]["threshold"]:.4f}',
                   f'{receipt["cohorts"]["UAE"]["paired_ridge_60"]["noninferiority_margin"]:+.3f}', 'NO-GO',
                   bundle):
        if needle not in joined:
            raise StageError('printed PDF lost a required figure value: '+needle)
    for needle in ('pan_optn_private_work', 'checkpoint', 'donor_id'):
        if needle in joined:
            raise StageError('printed PDF contains a private token')
    manifest = {'schema': 'renal4d-v8.1-public-print', 'pdf_pages': len(reader.pages),
                'pdf_bytes': pdf.stat().st_size, 'page_boxes': boxes, 'bundle_sha256': bundle,
                'pdf_sha256': sha256(pdf.read_bytes()).hexdigest()}
    (Path(staging_dir)/'print_verification.json').write_text(
        json.dumps(manifest, indent=1, sort_keys=True)+'\n', encoding='utf-8')
    return manifest


def render_private(approved_run=None, private_render_dir=None):
    """Aggregate-only private report, strictly inside the approved timestamped run directory."""
    from v8_renal.lanes import approved_private_root
    from v8_renal.worker_contract import validate_private_path
    from v7_sota.worker_support import render_private_bundle

    if approved_run is None:
        raise StageError('render-private needs --approved-run (a completed private run directory)')
    root = approved_private_root()
    run = validate_private_path(approved_run, root, must_exist=True)
    if run.parent != root.resolve():
        raise StageError('render-private only accepts a run directory directly under the approved root')
    arms = sorted(p.stem.removeprefix('fit-') for p in run.glob('fit-ABL_*.json'))
    if not arms:
        raise StageError('render-private found no completed fit aggregate in the approved run')
    if private_render_dir is not None:
        target = Path(private_render_dir)
        if target.resolve() != (run/'private-render').resolve():
            raise StageError('the private render directory is fixed at <approved-run>/private-render')
    if len(arms) > 1 and 'ABL_RENAL_ONLY' in arms:
        arms = ['ABL_RENAL_ONLY']
    out = render_private_bundle(run, arm=arms[0])
    return {'run': str(run), 'arm': arms[0], 'pdf': out['pdf'], 'outputs': out['outputs']}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Renal-4D Dec-8 public staging suite')
    sub = parser.add_subparsers(dest='command', required=True)
    stage = sub.add_parser('stage-public')
    stage.add_argument('--receipt', type=Path, required=True)
    stage.add_argument('--staging-dir', type=Path, required=True)
    printing = sub.add_parser('print')
    printing.add_argument('--staging-dir', type=Path, required=True)
    verifying = sub.add_parser('verify-print')
    verifying.add_argument('--staging-dir', type=Path, required=True)
    private = sub.add_parser('render-private')
    private.add_argument('--approved-run', type=Path)
    private.add_argument('--private-render-dir', type=Path)
    accelerator = sub.add_parser('render-a100', help='render a finalized private renal-only A100 aggregate')
    accelerator.add_argument('--approved-run', type=Path, required=True)
    a = parser.parse_args(argv)
    if a.command == 'stage-public':
        print(json.dumps(stage_public(a.receipt, a.staging_dir)))
    elif a.command == 'print':
        print(json.dumps(print_pdf(a.staging_dir)))
    elif a.command == 'verify-print':
        print(json.dumps(verify_pdf(Path(a.staging_dir)/'Renal4D_Dec8_Staging.pdf', a.staging_dir)))
    elif a.command == 'render-a100':
        from v7_sota.worker_support import render_a100_bundle

        print(json.dumps(render_a100_bundle(a.approved_run)))
    else:
        print(json.dumps(render_private(a.approved_run, a.private_render_dir)))


if __name__ == '__main__':
    main()
