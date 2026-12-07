"""Defense-dossier contract tests. Every input is invented and written under tmp_path."""
from hashlib import sha256
from html.parser import HTMLParser
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
from pathlib import Path
import re

import pytest
from PIL import Image
from pypdf import PdfReader

from v7_sota import worker_support as worker
from v8_renal import lanes

BRIEF = Path(__file__).resolve().parents[1] / '06_Experiments' / 'Unified' / 'v7_a100' / 'build_defense_brief.py'
ARM, KIDNEY_FIRST, BALANCED = 'ABL_RENAL_ONLY', 'ABL_KIDNEY_FIRST', 'ABL_BALANCED'
BUNDLE = 'a' * 64
PUBLIC_BUNDLE = 'b' * 64
SENTINEL = 'DO_NOT_PRINT_DONOR_PATH_VALUE'


def _module():
    spec = spec_from_file_location('defense_brief_test', BRIEF)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')
    return sha256(path.read_bytes()).hexdigest()


def _svg(label):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="300pt" height="120pt" '
            f'viewBox="0 0 300 120"><title>{label}</title><text x="10" y="20">{label}</text></svg>')


def _png():
    buffer = BytesIO()
    Image.new('RGB', (12, 12), 'white').save(buffer, format='PNG')
    return buffer.getvalue()


def _risk(auc, hajek):
    return {'auc': auc, 'hajek_brier': hajek, 'ipcw_brier': hajek + .02,
            'n': 62, 'cases': 20, 'controls': 38, 'unknown': 4, 'effective_support': 45.5}


def _contrast(brier=-.013, auc=.028):
    return {'brier_delta': brier, 'brier_ci95': [-.022, -.006], 'auc_delta': auc,
            'auc_ci95': [-.005, .063], 'rows': 62, 'components': 41, 'draws': 3999,
            'auc_valid_draws': 3777, 'verdict': 'lower_brier', 'scope': SENTINEL}


def _labs(coverage, width):
    return {'coverage': coverage + .01, 'simultaneous_coverage': coverage,
            'width_mg_dl': width, 'components': 41, 'observations': 58, 'empty': 0}


def _fit(run, arm):
    kidney = {
        'status': 'measured', 'n': 62, 'components': 41, 'private_rows': [SENTINEL],
        'risk': {'365': {'ensemble': _risk(.78321, .1294), 'boost': _risk(.725, .148),
                         'ridge': _risk(.705, .156), 'paired': {'ridge': _contrast()}},
                 '1825': {'ensemble': _risk(.65432, .2001), 'boost': None, 'ridge': _risk(None, .21)}},
        'mates': {'max_absolute_donor_term_gap': 0.0, 'pairs': 12345,
                  'conditional_nll': {'pairs': 15, 'mean': 1.3},
                  'cif_difference': {'pairs': 12345, 'mean_signed_risk_difference': .017}},
        'survival': {horizon: {'dr_cs_mondrian': {'simultaneous_coverage_bounds': [.9072, .9691],
                                                   'cap_only_rows': 0, 'components': 485},
                               'coarsened': {'simultaneous_coverage_bounds': [.9175, .9588],
                                             'cap_only_rows': 0, 'components': 485}}
                     for horizon in ('365', '1825')},
        'predictive_attribution': {'endpoints': {'cause1_cif_365d': {'2017–2023': {'deceased': {
            'status': 'measured', 'rows': 55, 'scored_folds': 4, 'variance_within_fold': .00263,
            'variance_between_folds': .0007, 'prediction_variance': .00333,
            'variance_allocation': {'donor': .0023, 'recipient': .0007, 'compatibility': -.00037,
                                    SENTINEL: 987654}}}}}},
        'lab_intervals': {'ensemble': {'lab1': {'metrics': {'v7_excess': _labs(.908, 1.62),
                                                            'csc_mondrian': _labs(.91, 1.41)},
                                               'observed_labs': 58, 'scored_components': 41}}},
        'architecture_selection': [
            {'outer_fold': fold, 'selected': 'wide_linear',
             'proper_brier_scores': {'selection_status': 'fallback_to_A0',
                                     'multinomial_screen': {'A1': {'delta': .0004, 'eligible': False}}}}
            for fold in range(5)] if arm == ARM else [
            {'outer_fold': fold, 'selected': 'sota_tabm' if fold == 4 else 'wide_linear',
             'proper_brier_scores': {'selection_status': 'measured' if fold == 4 else 'fallback_to_A0',
                                     'multinomial_screen': {'A1': {'delta': -.0017, 'eligible': fold == 4}}}}
            for fold in range(5)],
        'fit_receipts': [{'fold': fold, 'seed': 1729, 'epochs': 1, 'successful_steps': 96}
                         for fold in range(5)],
    }
    living = {'status': 'measured', 'risk': {'365': {'ensemble': _risk(.745, .131),
                                                     'boost': _risk(.582, .18),
                                                     'ridge': _risk(.636, .16),
                                                     'paired': {'ridge': _contrast(-.02, .019)}}}}
    recovery = {'status': 'measured', 'binary': {'endpoint2': {'ensemble': _risk(.586, .194)}}}
    name = f'fit-{arm}.json'
    value = dict(arm=arm, bundle=BUNDLE, status='completed',
                 cohorts=dict(kidney=kidney, living=living, recovery=recovery))
    return {name: _put(run / name, value)}


def _ancillary(run):
    primary = {'status': 'blocked',
               'reason': 'insufficient held-out assignment and complete-day support',
               'all_admitted_index_survivors': 17}
    transfer = {'status': 'measured', 'target_studies': {'thoracic365': [
        {'fold': 1, 'lane': 'renal_pretrained', 'target_steps': 96, 'source_steps': 96,
         'lab': {'1': _labs(.9343, 1.8602)}},
        {'fold': 1, 'lane': 'target_only_same_updates', 'target_steps': 96, 'source_steps': 0,
         'lab': {'1': _labs(.8833, 1.6088)}}]}}
    recovery = {'status': 'measured',
                'sensitivity': {'status': 'measured', 'manski_sample': [.21, .69]}}
    clocks = {'status': 'measured', 'scope': 'non-primary; specimen date is not proof of clinical availability',
              'prediction_sensitivity': {'status': 'measured', 'paired': {'365': {
                  'ridge': _contrast(.0012, .0031)}}}}
    name = f'renal-eval-{ARM}.json'
    value = dict(arm=ARM, bundle=BUNDLE, status='partial',
                 cohorts=dict(thoracic_cni={'primary_365_day_composite': primary},
                              renal_transfer=transfer, recovery=recovery, clock_sensitivity=clocks),
                 gates={'G_MATE_CANCEL': {'pass': True},
                        'G_MEMORY': {'pass': None, 'peak_rss_bytes': 575041536},
                        'G_RENAL_BRIER': {'pass': True},
                        'G_RENAL_KIDNEY_ISC': {'pass': False},
                        'G_RENAL_LAB_CQR': {'pass': True}})
    return {name: _put(run / name, value)}


def _contrasts(run):
    value = {'status': 'measured', 'bundle': BUNDLE, 'arms': dict.fromkeys((ARM, KIDNEY_FIRST, BALANCED), 'measured'),
             'contrasts_vs_balanced': {KIDNEY_FIRST: {'kidney': _contrast(-.000052, .00125),
                                                      'living': _contrast(-.000005, .00347)}},
             'renal_only_vs_kidney_first': {'kidney': _contrast(.000120, -.003174),
                                            'recovery': _contrast(-.000445, .001562)}}
    return {'contrasts.json': _put(run / 'contrasts.json', value)}


def _receipt(run, stage, arm, fold, outputs, *, bundle=BUNDLE, peak=419430400, wall=7.125):
    path = run / (f'{stage}-{arm}' + (f'-f{fold}' if fold is not None else '') + '.receipt.json')
    record = {'schema': 'renal4d-v8.1-worker-receipt', 'stage': stage, 'arm': arm, 'fold': fold,
              'inputs': {}, 'outputs': outputs, 'bundle': bundle, 'status': 'completed',
              'exit_code': 0, 'peak_bytes': peak, 'wall_seconds': wall, 'note': SENTINEL}
    path.write_text(json.dumps(record, sort_keys=True), encoding='utf-8')
    return path


def _public(root):
    """Synthetic public staging bundle covering every cell the dossier reads."""
    root.mkdir(parents=True, exist_ok=True)
    figures = ['F1_architecture', 'F2_molecular_points', 'F3_molecular_changes', 'F4_uae_forest',
               'F5_uae_bands', 'F6_uci_audit', 'F7_worker_isolation']
    assets = {}
    for stem in figures:
        for ext, data in (('svg', _svg(stem).encode()), ('png', _png())):
            name = f'{stem}.{ext}'
            (root / name).write_bytes(data)
            assets[name] = sha256(data).hexdigest()
    for name in ('V8_1_GATES.md', 'V8_1_METRICS.md', 'V8_1_METRICS.tex', 'Renal4D_Dec8_Staging.html'):
        (root / name).write_text('synthetic', encoding='utf-8')
        assets[name] = sha256((root / name).read_bytes()).hexdigest()
    receipt = {
        'schema': 'pan-optn-v7', 'stage': 'cpu', 'scope': 'public', 'status': 'completed',
        'configuration': {'analysis_lane': 'icmr_kidney', 'code_sha256': PUBLIC_BUNDLE,
                          'protocol': 'renal4d-v8.1-retrospective', 'seeds': [1729]},
        'verification': {'run_kind': 'public_benchmark', 'registry': 'not run',
                         'v4_files_verified': 68, 'v5_v6_files_verified': {
                             '05_Implementation/v5_frontier': 22, '05_Implementation/v6_pan_optn': 12,
                             '06_Experiments/Unified/v5_a100': 14, '06_Experiments/Unified/v6_a100': 4}},
        'cohorts': {
            'GSE131179': {'status': 'measured', 'people': 34, 'specimens': 34,
                          'source_sha256': '11' * 32,
                          'auc': {'v6': .92708, 'v7': .97222},
                          'brier': {'v6': .116181, 'v7': .073532},
                          'component_weighted_log_loss': {'v6': .356459, 'v7': .251328}},
            'GSE230858': {'status': 'measured', 'people': 108, 'specimens': 108,
                          'source_sha256': '22' * 32,
                          'auc': {'v6': .780208, 'v7': .797569},
                          'brier': {'v6': .183313, 'v7': .175454},
                          'component_weighted_log_loss': {'v6': .557285, 'v7': .535432}},
            'GSE275824': {'status': 'measured', 'people': 22, 'specimens': 61,
                          'source_sha256': '33' * 32,
                          'auc': {'v6': .766150, 'v7': .777778},
                          'brier': {'v6': .165529, 'v7': .157623},
                          'component_weighted_log_loss': {'v6': .497574, 'v7': .482264}},
            'UAE': {'status': 'measured', 'people': 485, 'source_sha256': '44' * 32,
                    'paired_ridge_60': {'brier_delta': -.002031, 'brier_ci95': [-.003607, -.000513],
                                        'auc_delta': .007870, 'auc_ci95': [-.003295, .018281],
                                        'brier_gate': True, 'auc_gate': True,
                                        'noninferiority_margin': .002},
                    'mondrian_high_risk': {'gate': False, 'high_risk_cap_only_rows': 2,
                                           'high_risk_rows': 122, 'supported_folds': 5},
                    'rank_lower': {'cap_only': 0, 'coverage_bounds': [.9134, .9546],
                                   'mean_band_length': 18.2},
                    'rank_mondrian_lower': {'cap_only': 0, 'coverage_bounds': [.9381, .9794],
                                            'width_one_month': 143}},
            'UCI_CKD': {'status': 'measured', 'n': 400, 'source_sha256': '55' * 32,
                        'feature_audit': {'alpha': .1, 'frozen_v6_parity': True,
                                          'label_conditional': {'coverage_ckd': .9042,
                                                                'coverage_notckd': .96},
                                          'means': {'clinical_only': {'auc': .86694, 'brier': .136335,
                                                                      'coverage': .92511,
                                                                      'average_set_size': 1.32493},
                                                    'clinical_plus_sc_al': {'auc': .955335, 'brier': .080806,
                                                                            'coverage': .92511,
                                                                            'average_set_size': 1.07523},
                                                    'clinical_plus_sc_al_30pct_masked': {'auc': .899431,
                                                                                         'brier': .143643,
                                                                                         'coverage': .825192,
                                                                                         'average_set_size': 1.08292},
                                                    'full': {'auc': .991796, 'brier': .021029,
                                                             'coverage': .902646,
                                                             'average_set_size': .910184}}}},
            'GSE142667': {'status': 'blocked', 'code': 'unverified_grouping', 'reason': 'no crosswalk'},
            'GSE75693': {'status': 'blocked', 'code': 'unverified_grouping', 'reason': 'no crosswalk'},
            'Serum': {'status': 'blocked', 'code': 'unverified_grouping', 'reason': 'no crosswalk'}},
        'gates': {
            'G_DIAG_GSE131179_AUC': {'pass': True, 'observed': .97222, 'threshold': .9688},
            'G_DIAG_GSE131179_BRIER': {'pass': True, 'observed': .073532, 'threshold': .0791},
            'G_DIAG_GSE131179_LOGLOSS': {'pass': True, 'observed': .251328, 'threshold': .376459},
            'G_DIAG_GSE230858_AUC': {'pass': True, 'observed': .797569, 'threshold': .775208},
            'G_DIAG_GSE230858_BRIER': {'pass': True, 'observed': .175454, 'threshold': .188313},
            'G_DIAG_GSE230858_LOGLOSS': {'pass': True, 'observed': .535432, 'threshold': .577285},
            'G_DIAG_GSE275824_AUC': {'pass': True, 'observed': .777778, 'threshold': .761150},
            'G_DIAG_GSE275824_BRIER': {'pass': True, 'observed': .157623, 'threshold': .170529},
            'G_DIAG_GSE275824_LOGLOSS': {'pass': True, 'observed': .482264, 'threshold': .517574},
            'G_FROZEN': {'pass': True, 'observed': 120, 'threshold': 120},
            'G_QUARANTINE': {'pass': True},
            'G_UAE_AUC_NONINF': {'pass': True, 'ci95': [-.003295, .018281]},
            'G_UAE_BRIER_NONINF': {'pass': True, 'ci95': [-.003607, -.000513], 'threshold': .002},
            'G_UAE_MONDRIAN': {'pass': False, 'observed': 2, 'threshold': 0},
            'G_UCI_CONTROL': {'pass': True}},
        'resources': {'peak_rss_bytes': 434958336, 'wall_seconds': 479.7836},
        'environment': {},
    }
    receipt_sha = _put(root / 'results_cpu_v8_kidney.json', receipt)
    manifest = {'schema': 'renal4d-v8.1-public-staging', 'scope': 'public',
                'bundle_sha256': PUBLIC_BUNDLE, 'receipt_sha256': receipt_sha,
                'gates_passed': 14, 'wall_seconds': 12.019, 'figures': figures, 'assets': assets}
    (root / 'staging_manifest.json').write_text(json.dumps(manifest, indent=1), encoding='utf-8')
    return root


def _private_run(tmp_path, monkeypatch):
    root = tmp_path / 'approved'
    run = root / '20261206T123456Z-synthetic'
    run.mkdir(parents=True)
    monkeypatch.setattr(lanes, 'approved_private_root', lambda: root)
    return run


def _populate_private(run):
    digests = {}
    digests.update(_fit(run, ARM))
    digests.update(_fit(run, KIDNEY_FIRST))
    digests.update(_fit(run, BALANCED))
    digests.update(_ancillary(run))
    digests.update(_contrasts(run))
    for arm in (ARM, KIDNEY_FIRST, BALANCED):
        for fold in range(5):
            _receipt(run, 'fit', arm, fold,
                     {f'shards/fit/{arm}-f{fold}/manifest.json': 'e' * 64}, peak=432 * (1 << 20),
                     wall=98.7654)
            _receipt(run, 'score', arm, fold, {f'shards/score/{arm}-f{fold}/manifest.json': 'f' * 64})
        _receipt(run, 'score', arm, None, {f'fit-{arm}.json': digests[f'fit-{arm}.json']})
    _receipt(run, 'audit', ARM, None, {'audit.json': 'd' * 64}, peak=575041536, wall=226.1812)
    _receipt(run, 'renal-eval', ARM, None,
             {f'renal-eval-{ARM}.json': digests[f'renal-eval-{ARM}.json']})
    _receipt(run, 'contrasts', ARM, None, {'contrasts.json': digests['contrasts.json']})
    render = run / 'private-render'
    render.mkdir()
    tables = {'arm': ARM, 'bundle': BUNDLE,
              'sections': [{'figure': f'F{i}', 'table': 'I', 'title': 'synthetic', 'note': '',
                            'parts': []} for i in range(6, 11)]}
    (render / 'private_tables.json').write_text(json.dumps(tables), encoding='utf-8')
    for i in range(6, 11):
        (render / f'F{i}.svg').write_text(_svg(f'F{i}'), encoding='utf-8')
        (render / f'F{i}.png').write_bytes(_png())
    return run


class _Document(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []
        self.text = []

    def feed(self, data):
        self.text.append(data)
        return super().feed(data)

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


def _page_boxes(pdf):
    return [(float(p.mediabox.width), float(p.mediabox.height)) for p in PdfReader(pdf).pages]


def test_end_to_end_dossier_is_receipt_bound_and_print_ready(tmp_path, monkeypatch):
    run = _populate_private(_private_run(tmp_path, monkeypatch))
    public = _public(tmp_path / 'public')
    brief = _module()
    result = brief.build(public, run)
    out = run / 'defense-deck'
    assert set(result['outputs']) == {
        'defense-deck/Renal4D_BTP_Defense_Brief.html',
        'defense-deck/Renal4D_BTP_Defense_Brief.md',
        'defense-deck/Renal4D_BTP_Defense_Brief.pdf'}
    for relpath, digest in result['outputs'].items():
        assert sha256((run / relpath).read_bytes()).hexdigest() == digest
    assert result['public_bundle'] == PUBLIC_BUNDLE and result['private_bundle'] == BUNDLE
    assert result['publish'] == 'pending'
    assert result['receipts'] == len(list(run.glob('*.receipt.json'))) == 36
    html = (out / 'Renal4D_BTP_Defense_Brief.html').read_text(encoding='utf-8')
    document = _Document()
    document.feed(html)
    images = [attrs for tag, attrs in document.tags if tag == 'img']
    assert len(images) == 12
    assert all(a['src'].startswith('data:image/svg+xml;base64,') for a in images)
    csp, = [a['content'] for tag, a in document.tags
            if tag == 'meta' and a.get('http-equiv') == 'Content-Security-Policy']
    assert "default-src 'none'" in csp and 'img-src data:' in csp and "style-src 'unsafe-inline'" in csp
    assert not any(tag in {'script', 'iframe', 'link'}
                   or ('src' in a and not a['src'].startswith('data:'))
                   for tag, a in document.tags)
    assert '@page' in html and '13mm' in html and 'break-inside: avoid' in html
    for name in ('Renal4D_BTP_Defense_Brief.html', 'Renal4D_BTP_Defense_Brief.md'):
        text = (out / name).read_text(encoding='utf-8')
        for value in ('0.78321', '0.65432', '-0.002031', '0.00787', '0.908', '0.9072', '548.4', '36',
                      'Pending', 'fallback_to_A0', 'sota_tabm', 'insufficient held-out assignment',
                      PUBLIC_BUNDLE):
            assert value in text, (name, value)
        assert all(value not in text for value in (SENTINEL, str(run), '987654'))
        assert 'Publish receipt' in text
    markdown = (out / 'Renal4D_BTP_Defense_Brief.md').read_text(encoding='utf-8')
    assert markdown.count('## Honest interpretation, limitations and next scaling step') == 1
    assert markdown.count('### Kidney architecture selection') == 1
    assert '.- Non-primary evidence' not in markdown
    assert '\n- Non-primary evidence:' in markdown
    pages = PdfReader(out / 'Renal4D_BTP_Defense_Brief.pdf').pages
    assert len(pages) == result['pdf']['pages'] > 0
    assert all((w, h) == pytest.approx((595.28, 841.89), abs=2) for w, h in _page_boxes(
        out / 'Renal4D_BTP_Defense_Brief.pdf'))
    printed = ' '.join(p.extract_text() for p in pages)
    assert '0.78321' in printed and 'Pending' in printed and SENTINEL not in printed
    assert not any(p.name.startswith('.defense-brief-') for p in run.iterdir())
    with pytest.raises(FileExistsError):
        brief.build(public, run)


@pytest.mark.parametrize('fault', ['public-receipt-digest', 'public-asset-digest',
                                   'private-fit-digest', 'private-foreign-bundle',
                                   'private-missing-receipt', 'private-missing-render',
                                   'public-manifest-missing'])
def test_unbound_or_tampered_evidence_is_rejected_before_rendering(tmp_path, monkeypatch, fault):
    run = _populate_private(_private_run(tmp_path, monkeypatch))
    public = _public(tmp_path / 'public')
    if fault == 'public-receipt-digest':
        p = public / 'results_cpu_v8_kidney.json'
        p.write_bytes(p.read_bytes() + b'\n')
    elif fault == 'public-asset-digest':
        (public / 'F2_molecular_points.svg').write_text(_svg('tampered'), encoding='utf-8')
    elif fault == 'private-fit-digest':
        p = run / f'fit-{ARM}.json'
        p.write_bytes(p.read_bytes() + b'\n')
    elif fault == 'private-foreign-bundle':
        p = run / 'contrasts-ABL_RENAL_ONLY.receipt.json'
        record = json.loads(p.read_text(encoding='utf-8'))
        record['bundle'] = 'c' * 64
        p.write_text(json.dumps(record), encoding='utf-8')
    elif fault == 'private-missing-receipt':
        (run / 'renal-eval-ABL_RENAL_ONLY.receipt.json').unlink()
    elif fault == 'private-missing-render':
        (run / 'private-render' / 'F6.svg').unlink()
    else:
        manifest = json.loads((public / 'staging_manifest.json').read_text(encoding='utf-8'))
        del manifest['receipt_sha256']
        (public / 'staging_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    monkeypatch.setattr(worker, '_edge_pdf', lambda *_: pytest.fail('unverified evidence reached printing'))
    with pytest.raises(ValueError, match='digest|receipt|bundle|manifest|private-render|missing|asset'):
        _module().build(public, run)
    assert not (run / 'defense-deck').exists()


@pytest.mark.parametrize('kind', ['onedrive-output', 'output-outside-run', 'run-outside-root'])
def test_registered_storage_boundary_is_enforced(tmp_path, monkeypatch, kind):
    run = _populate_private(_private_run(tmp_path, monkeypatch))
    public = _public(tmp_path / 'public')
    out = None
    if kind == 'onedrive-output':
        out = tmp_path / 'OneDrive' / 'defense-deck'
    elif kind == 'output-outside-run':
        out = tmp_path / 'elsewhere' / 'defense-deck'
    else:
        import shutil

        outside = tmp_path / 'outside' / run.name
        outside.parent.mkdir()
        shutil.copytree(run, outside)
        run = outside
    monkeypatch.setattr(worker, '_edge_pdf', lambda *_: pytest.fail('unregistered output reached printing'))
    with pytest.raises(ValueError, match='approved|OneDrive|registered|root|run'):
        _module().build(public, run, out_dir=out)
    assert not (tmp_path / 'OneDrive' / 'defense-deck').exists()
    assert not (tmp_path / 'elsewhere').exists()


def test_missing_or_malformed_aggregate_raises_value_error_not_silent_omission(tmp_path, monkeypatch):
    run = _populate_private(_private_run(tmp_path, monkeypatch))
    public = _public(tmp_path / 'public')
    (run / f'fit-{KIDNEY_FIRST}.json').unlink()
    monkeypatch.setattr(worker, '_edge_pdf', lambda *_: pytest.fail('missing aggregate reached printing'))
    with pytest.raises(ValueError, match='fit-ABL_KIDNEY_FIRST|digest|receipt|missing'):
        _module().build(public, run)
    assert not (run / 'defense-deck').exists()
