"""Private-render contract tests. Every input is invented and written under tmp_path."""
from hashlib import sha256
from html.parser import HTMLParser
from io import BytesIO
import json
from types import SimpleNamespace
import threading

import pytest
from PIL import Image
from pypdf import PdfReader

from v7_sota import worker_support as worker
from v8_renal import lanes
from v8_renal.worker_contract import ARMS, StageReceipt

ARM, KIDNEY_FIRST, BALANCED = ARMS
BUNDLE = 'a' * 64
SENTINEL = 'DO_NOT_PRINT_DONOR_PATH_VALUE'


def _put(run, name, value):
    p = run / name
    p.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')
    return sha256(p.read_bytes()).hexdigest()


def _receipt(run, stage, outputs, *, fold=None, arm=ARM, bundle=BUNDLE, peak=419430400, wall=7.125,
             inputs=None):
    tag = '' if fold is None else f'-f{fold}'
    path = run / f'{stage}-{arm}{tag}.receipt.json'
    StageReceipt(str(run), stage, arm, fold, inputs or {}, outputs, bundle, 'completed', 0, peak, wall,
                 SENTINEL).write(path)
    return path


def _aggregate(run, prefix, cohorts, *, status='completed', **extra):
    name = f'{prefix}-{ARM}.json'
    return {name: _put(run, name, dict(arm=ARM, bundle=BUNDLE, cohorts=cohorts, status=status, **extra))}


@pytest.fixture
def run(tmp_path, monkeypatch):
    root = tmp_path / 'approved'
    path = root / '20261206T123456Z-synthetic'
    path.mkdir(parents=True)
    monkeypatch.setattr(lanes, 'approved_private_root', lambda: root)
    return path


def _risk(auc, hajek):
    return {'auc': auc, 'hajek_brier': hajek, 'ipcw_brier': hajek + .02,
            'n': 62, 'cases': 20, 'controls': 38, 'unknown': 4, 'effective_support': 45.5}


def _contrast(brier=-.013, auc=.028):
    return {'brier_delta': brier, 'brier_ci95': [-.022, -.006], 'auc_delta': auc,
            'auc_ci95': [-.005, .063], 'rows': 62, 'components': 41, 'draws': 3999,
            'auc_valid_draws': 3777, 'verdict': 'lower_brier', 'scope': SENTINEL}


def _labs(coverage, width):
    return {'coverage': coverage + .01, 'simultaneous_coverage': coverage,
            'width_mg_dl': width, 'components': 41, 'observations': 58, 'empty': 2}


def _fit(run, measured=False):
    kidney = {'status': 'measured', 'n': 62, 'components': 41, 'private_rows': [SENTINEL]}
    living = {'status': 'measured'}
    recovery = {'status': 'measured'}
    if measured:
        kidney.update(
            risk={'365': {'ensemble': _risk(.78321, .1294), 'boost': _risk(.725, .148),
                          'ridge': _risk(.705, .156), 'paired': {'ridge': _contrast()}},
                  '1825': {'ensemble': _risk(.65432, .2001), 'boost': None, 'ridge': _risk(None, .21)}},
            mates={'max_absolute_donor_term_gap': 0.0, 'conditional_nll': {'pairs': 15, 'mean': 1.3},
                   'cif_difference': {'pairs': 14, 'mean_signed_risk_difference': .017}},
            predictive_attribution={'endpoints': {'cause1_cif_365d': {'2017–2023': {'deceased': {
                'status': 'measured', 'rows': 55, 'scored_folds': 4, 'variance_within_fold': .00263,
                'variance_between_folds': .0007, 'prediction_variance': .00333,
                'variance_allocation': {'donor': .0023, 'recipient': .0007, 'compatibility': -.00037,
                                        SENTINEL: 987654}}}}}},
            lab_intervals={'ensemble': {'lab1': {'metrics': {'v7_excess': _labs(.89, 1.62),
                                                              'csc_mondrian': _labs(.91, 1.41)},
                                                 'observed_labs': 58, 'scored_components': 41}}},
            clinical_clock_sensitivity={'status': 'measured', 'folds': [
                {'outer_fold': 0, 'strict': {'ipcw_risk': {'365': _risk(.697, .167)}},
                 'date_proxy': {'ipcw_risk': {'365': _risk(.98765, .119)}}}]},
        )
        living['risk'] = {'365': {'ensemble': _risk(.745, .131)}}
        recovery['binary'] = {'endpoint2': {'ensemble': _risk(.586, .194)}}
    return _receipt(run, 'score', _aggregate(run, 'fit', dict(kidney=kidney, living=living, recovery=recovery)))


def _ancillary(run, measured=False):
    primary = {'status': 'blocked', 'reason': SENTINEL}
    transfer = {'status': 'blocked'}
    recovery = {'status': 'measured', 'sensitivity': {'status': 'blocked'}}
    if measured:
        primary = {'status': 'measured', 'dvds': {'components': 37, 'grid_tipping_point': 1.5,
                   'curve': [{'gamma': 1., 'lower': .0123, 'upper': .0123, 'ordered': True,
                              'component_bootstrap_outer_band': [-.013, .039]},
                             {'gamma': 1.5, 'lower': -.031, 'upper': .046, 'ordered': True},
                             {'gamma': 2., 'lower': .081, 'upper': .045, 'ordered': False}]}}
        transfer = {'status': 'measured', 'target_studies': {'thoracic365': [
            {'fold': 1, 'lane': 'renal_pretrained', 'target_steps': 4, 'source_steps': 4,
             'lab': {'1': _labs(.8421, 1.23)}},
            {'fold': 1, 'lane': 'target_only_same_updates', 'target_steps': 4, 'source_steps': 0,
             'lab': {'1': _labs(.833, 1.44)}}]}}
        recovery['sensitivity']['manski_sample'] = [.21, .69]
    cohorts = dict(recovery=recovery, thoracic_cni={'status': primary['status'], 'primary_365_day_composite': primary},
                   renal_transfer=transfer)
    score = run / f'score-{ARM}.receipt.json'
    return _receipt(run, 'renal-eval', _aggregate(run, 'renal-eval', cohorts, gates={'G_MATE_CANCEL': {'pass': True}},
                                                 status='partial' if not measured else 'completed'),
                    inputs={score.name: sha256(score.read_bytes()).hexdigest()})


def _contrasts(run):
    contrast = _contrast()
    values = {'status': 'measured', 'arms': dict.fromkeys(ARMS, 'measured'), 'bundle': BUNDLE,
              'contrasts_vs_balanced': {ARM: {'kidney': contrast}, KIDNEY_FIRST: {'living': contrast}},
              'renal_only_vs_kidney_first': {'recovery': _contrast(-.016, None)}}
    return _receipt(run, 'contrasts', {'contrasts.json': _put(run, 'contrasts.json', values)})


class _Document(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.tags = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


def test_measured_report_uses_receipted_evidence_in_self_contained_print_bundle(run):
    _fit(run, measured=True)
    _ancillary(run, measured=True)
    _contrasts(run)
    _receipt(run, 'fit', {'never-open.checkpoint': 'b' * 64}, fold=0, peak=432 * (1 << 20), wall=98.7654)
    _receipt(run, 'fit', {}, fold=1, peak=0, wall=923.4567)  # no measurement; not a valid timing sample
    _receipt(run, 'fit', {'another.checkpoint': 'c' * 64}, fold=2, bundle='d' * 64, wall=823.4567)
    _put(run, 'worker_summary.json', {'peak_bytes': 99887766, 'wall_seconds': 723.4567})
    result = worker.render_private_bundle(run, arm=ARM)
    assert result['bundle'] == BUNDLE
    out = run / 'private-render'
    names = {f'F{i}.{ext}' for i in range(6, 11) for ext in ('png', 'svg')}
    names |= {'private_report.html', 'private_report.pdf', 'private_report.md', 'private_report.tex',
              'private_tables.json'}
    assert set(result['outputs']) == {f'private-render/{name}' for name in names}
    for relpath, digest in result['outputs'].items():
        assert sha256((run / relpath).read_bytes()).hexdigest() == digest
    for i in range(6, 11):
        with Image.open(out / f'F{i}.png') as im:
            assert min(im.size) > 750
            assert im.info['dpi'] == pytest.approx((300, 300), abs=.1)
        svg = (out / f'F{i}.svg').read_text(encoding='utf-8')
        assert '<path' in svg and '<image' not in svg and SENTINEL not in svg
    assert 'AUROC' in (out / 'F6.svg').read_text(encoding='utf-8')
    assert r'\mathdefault' not in (out / 'F8.svg').read_text(encoding='utf-8')
    f9 = (out / 'F9.svg').read_text(encoding='utf-8')
    assert 'Gamma' in f9 and 'Same total' not in f9  # unsupported compute control was not measured
    assert 'MiB' in (out / 'F10.svg').read_text(encoding='utf-8')
    html = (out / 'private_report.html').read_text(encoding='utf-8')
    tags = _Document(html).tags
    assert len([1 for tag, attrs in tags if tag == 'img' and attrs['src'].startswith('data:image/svg+xml')]) == 5
    csp, = [a['content'] for tag, a in tags if tag == 'meta' and a.get('http-equiv') == 'Content-Security-Policy']
    assert "default-src 'none'" in csp
    assert not any(tag in {'script', 'iframe', 'link'} or ('src' in a and not a['src'].startswith('data:')) for tag, a in tags)
    for name in ('private_report.html', 'private_report.md', 'private_report.tex', 'private_tables.json'):
        text = (out / name).read_text(encoding='utf-8')
        for value in ('0.78321', '0.65432', '-0.00037', '0.98765', '98.765', '432', '0.8421', 'non-primary'):
            assert value in text, (name, value)
        assert all(value not in text for value in (SENTINEL, '923.4567', '823.4567', '723.4567', str(run)))
    pages = PdfReader(out / 'private_report.pdf').pages
    assert len(pages) == result['pdf']['pages']
    assert all((float(p.mediabox.width), float(p.mediabox.height)) == pytest.approx((595.28, 841.89), abs=2)
               for p in pages)
    printed = ' '.join(p.extract_text() for p in pages)
    assert '0.78321' in printed and 'non-primary' in printed and SENTINEL not in printed
    assert not any(p.is_dir() for p in out.iterdir())  # no saved browser profile, cache or temp data


def test_auxiliary_clock_prediction_sensitivity_in_all_private_formats(run):
    score = _fit(run)
    comparisons = {'365': {'ridge': _contrast(-.01321, .02871), 'boost': _contrast(-.01722, .03272)},
                   '1825': {'ridge': _contrast(-.01923, .03473), 'boost': _contrast(-.02124, None)}}
    clocks = {'status': 'measured', 'prediction_sensitivity':
              {'status': 'measured', 'scope': SENTINEL, 'paired': comparisons}}
    _receipt(run, 'renal-eval', _aggregate(run, 'renal-eval', {'clock_sensitivity': clocks}),
             inputs={score.name: sha256(score.read_bytes()).hexdigest()})
    worker.render_private_bundle(run, arm=ARM)
    out = run / 'private-render'
    title = 'Date proxy vs strict (non-primary; not verified clinical availability)'
    tables = json.loads((out / 'private_tables.json').read_bytes())
    table, = [t for s in tables['sections'] for t in s['parts'] if t['caption'].startswith(title)]
    assert table['headings'] == ['Horizon', 'Comparator', 'HT Brier delta', '95% CI', 'AUROC delta', '95% CI',
                                 'Rows', 'Components']
    expected = [[365, 'Ridge', -.01321, [-.022, -.006], .02871, [-.005, .063], 62, 41],
                [365, 'Boost', -.01722, [-.022, -.006], .03272, [-.005, .063], 62, 41],
                [1825, 'Ridge', -.01923, [-.022, -.006], .03473, [-.005, .063], 62, 41],
                [1825, 'Boost', -.02124, [-.022, -.006], None, [-.005, .063], 62, 41]]
    assert table['rows'] == expected
    assert not any(t['caption'].startswith('Clock sensitivity (non-primary; inner development')
                   for s in tables['sections'] for t in s['parts'])
    printed = ' '.join(' '.join(p.extract_text().split()) for p in PdfReader(out / 'private_report.pdf').pages)
    for text in (printed, *((out / f'private_report.{ext}').read_text(encoding='utf-8')
                            for ext in ('md', 'html', 'tex'))):
        assert title in text and SENTINEL not in text
        for r in expected:
            assert f'{r[2]:g}' in text
        assert 'Not measured' in text


def _a4_pdf():
    from pypdf import PdfWriter

    buffer = BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=595.28, height=841.89)
    writer.write(buffer)
    return buffer.getvalue()


@pytest.mark.skipif(worker.os.name != 'nt', reason='reproduces the Windows Edge exit/flush ordering')
def test_edge_zero_exit_can_precede_readable_pdf(run, monkeypatch):
    html, pdf = run / 'report.html', run / 'report.pdf'
    html.write_text('<p>synthetic</p>', encoding='utf-8')
    complete = _a4_pdf()
    flush = None

    def browser(args, **kwargs):
        nonlocal flush
        assert '--no-pdf-header-footer' in args and '--no-sandbox' not in args
        assert args[-1] == html.as_uri()
        pdf.write_bytes(complete[:24])  # file exists but the trailer is not yet flushed
        flush = threading.Timer(.2, lambda: pdf.write_bytes(complete))
        flush.start()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(worker.subprocess, 'run', browser)
    try:
        assert worker._edge_pdf(html, pdf) == {'pages': 1, 'bytes': len(complete)}
    finally:
        if flush is not None:
            flush.join()


def test_linux_print_resolves_chromium_and_keeps_the_sandbox(run, monkeypatch):
    html, pdf = run / 'report.html', run / 'report.pdf'
    html.write_text('<p>synthetic</p>', encoding='utf-8')
    import shutil
    import sys

    monkeypatch.setattr(sys, 'platform', 'linux')
    monkeypatch.setattr(worker, 'os', SimpleNamespace(name='posix', environ=worker.os.environ, fstat=worker.os.fstat))
    monkeypatch.setattr(shutil, 'which', lambda name: '/usr/bin/chromium' if name == 'chromium' else None)

    def browser(args, **kwargs):
        assert args[0] == '/usr/bin/chromium' and '--no-sandbox' not in args
        pdf.write_bytes(_a4_pdf())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(worker.subprocess, 'run', browser)
    assert worker._edge_pdf(html, pdf)['pages'] == 1


def test_failed_print_does_not_commit_output_and_can_be_retried(run, monkeypatch):
    _fit(run)
    original = worker._edge_pdf

    def fail(html, pdf):
        assert html.is_file()
        pdf.write_bytes(b'%PDF-partial')
        raise RuntimeError('synthetic printer failure')

    monkeypatch.setattr(worker, '_edge_pdf', fail)
    before = set(run.iterdir())
    with pytest.raises(RuntimeError, match='synthetic printer failure'):
        worker.render_private_bundle(run, arm=ARM)
    assert set(run.iterdir()) == before
    monkeypatch.setattr(worker, '_edge_pdf', original)
    result = worker.render_private_bundle(run, arm=ARM)
    assert result['pdf']['pages'] == len(PdfReader(run / 'private-render' / 'private_report.pdf').pages)
    with pytest.raises(FileExistsError):
        worker.render_private_bundle(run, arm=ARM)


def _a100_receipt(run, *, status='partial', bf16=True):
    from v7_sota.release import HERE, configurations, fingerprint, verify_frozen

    _fit(run, measured=True)
    fit = json.loads((run / f'fit-{ARM}.json').read_bytes())
    cohorts = dict(fit['cohorts'], thoracic_cni={'status': 'blocked', 'reason': SENTINEL},
                   renal_transfer={'status': 'blocked'})
    del cohorts['kidney']['private_rows']  # the A100 aggregate receipt does not admit rows at all
    legacy, cfg = configurations()
    name = 'results_a100_v8.json'
    digest = _put(run, name, {
        'schema': 'pan-optn-v7', 'stage': 'a100', 'scope': 'registry-private', 'status': status,
        'configuration': {'analysis_lane': 'renal_only', 'protocol': 'v8', 'code_sha256': fingerprint(),
                          'protocol_sha256': sha256((HERE / 'protocol.json').read_bytes()).hexdigest(),
                          'evaluation': cfg['renal_4d']['evaluation'], 'seeds': list(range(legacy['seed'], legacy['seed'] + 5))},
        'cohorts': cohorts, 'gates': {'G_MATE_CANCEL': {'pass': True}, 'G_MEMORY': {'pass': None}},
        'verification': dict(verify_frozen(), run_kind='registry_fit', registry='locked v6 arrays verified read-only'),
        'environment': {'device': 'cuda', 'bf16_verified': bf16, 'gpu': 'NVIDIA A100-SXM4-80GB',
                        'vram_bytes': 80 * (1 << 30), 'cuda_allocator_oom_verified': True,
                        'sota_tabm_step_verified': True},
        'resources': {'peak_rss_bytes': 512 * (1 << 20), 'wall_seconds': 44.25},
    })
    return run / name, digest


def test_render_a100_cli_uses_only_the_aggregate_and_labels_whole_run_rss(run, capsys):
    from importlib.util import module_from_spec, spec_from_file_location
    from v7_sota.release import HERE

    path, digest = _a100_receipt(run)
    for p in run.glob('*ABL*.json'):
        p.unlink()  # no worker receipts are available on the A100 path
    spec = spec_from_file_location('suite_a100_test', HERE / 'v8_publication_suite.py')
    suite = module_from_spec(spec)
    spec.loader.exec_module(suite)
    suite.main(['render-a100', '--approved-run', str(run)])
    out = run / 'private-render'
    report = (out / 'private_report.md').read_text(encoding='utf-8')
    assert '0.78321' in report and SENTINEL not in report
    assert 'whole-run' in report and '44.25' in report and 'G_MEMORY | Pending' in report
    assert 'partial' in report.lower() and digest in report
    assert all((out / f'F{i}.{ext}').is_file() for i in range(6, 11) for ext in ('png', 'svg'))
    assert len(PdfReader(out / 'private_report.pdf').pages) > 0
    assert json.loads(capsys.readouterr().out)['receipt_sha256'] == digest
    assert sha256(path.read_bytes()).hexdigest() == digest


def test_render_a100_refuses_unverified_bf16(run):
    _a100_receipt(run, bf16=False)
    with pytest.raises(ValueError, match='BF16'):
        worker.render_a100_bundle(run)
    assert not (run / 'private-render').exists()


def test_pending_optional_work_and_blocked_sensitivity_are_explicit(run):
    _fit(run)
    _ancillary(run)
    worker.render_private_bundle(run, arm=ARM)
    out = run / 'private-render'
    md = (out / 'private_report.md').read_text(encoding='utf-8')
    assert 'Pending' in md and 'Blocked' in md and 'not measured' in md.lower()
    assert 'non-primary' in md and 'G_MATE_CANCEL' in md
    assert '0.00000' not in md  # missing is never a plotted/printed zero
    svg = (out / 'F7.svg').read_text(encoding='utf-8')
    assert 'Pending' in svg and 'Donor gap: not measured' in svg


@pytest.mark.parametrize('fault', ['missing-fit-receipt', 'fit-digest', 'fit-foreign-bundle', 'ancillary-digest',
                                   'ancillary-orphan', 'ancillary-stale-score-receipt', 'contrast-digest', 'contrast-orphan'])
def test_unbound_evidence_is_rejected_before_rendering(run, monkeypatch, fault):
    score = _fit(run)
    ancillary = _ancillary(run)
    contrast = _contrasts(run)
    if fault == 'fit-foreign-bundle':
        record = json.loads(score.read_text(encoding='utf-8'))
        record['bundle'] = 'f' * 64
        _put(run, score.name, record)
    elif fault == 'fit-digest':
        p = run / f'fit-{ARM}.json'
        p.write_bytes(p.read_bytes() + b'\n')
    elif fault == 'ancillary-digest':
        p = run / f'renal-eval-{ARM}.json'
        p.write_bytes(p.read_bytes() + b'\n')
    elif fault == 'ancillary-stale-score-receipt':
        record = json.loads(score.read_text(encoding='utf-8'))
        record['wall_seconds'] = 1.0
        _put(run, score.name, record)
    elif fault == 'contrast-digest':
        p = run / 'contrasts.json'
        p.write_bytes(p.read_bytes() + b'\n')
    else:
        {'missing-fit-receipt': score, 'ancillary-orphan': ancillary, 'contrast-orphan': contrast}[fault].unlink()
    monkeypatch.setattr(worker, '_edge_pdf', lambda *_: pytest.fail('unverified evidence reached rendering'))
    with pytest.raises(ValueError, match='receipt|digest|bundle'):
        worker.render_private_bundle(run, arm=ARM)
    assert not (run / 'private-render').exists()


@pytest.mark.parametrize('kind', ['outside', 'not-timestamped', 'unregistered-arm'])
def test_requires_an_approved_direct_timestamped_run_and_registered_arm(run, monkeypatch, kind):
    arm = ARM
    if kind == 'outside':
        run = run.parent.parent / run.name
        run.mkdir()
    elif kind == 'not-timestamped':
        run = run.parent / 'untimestamped'
        run.mkdir()
    else:
        arm = '../unregistered'
    if arm == ARM:
        _fit(run)
    monkeypatch.setattr(worker, '_edge_pdf', lambda *_: pytest.fail('unapproved evidence reached rendering'))
    with pytest.raises(ValueError, match='approved|timestamp|arm'):
        worker.render_private_bundle(run, arm=arm)
    assert not (run / 'private-render').exists()
