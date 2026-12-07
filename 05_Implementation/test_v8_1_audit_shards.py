"""Synthetic raw STAR replay only; no real archives, cache or private receipt are read."""

from datetime import date, timedelta
import csv
import io
import json
from pathlib import Path
import sys
from types import ModuleType
import weakref
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from numpy.testing import assert_array_equal
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v6_pan_optn.cache import ARRAYS, write_study
from v6_pan_optn.star_data import BASE, COMMON, DRUGS, KIDNEY, KINDS, LIVER, THORACIC
from v7_sota import registry_inputs as registry
from v8_renal.lanes import FoldLock
from v8_renal.worker_contract import streaming_lock


def _csv(rows, columns=()):
    out = io.StringIO()
    fields = list(dict.fromkeys([*columns, *(k for row in rows for k in row)]))
    writer = csv.DictWriter(out, fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def _raw_tables():
    def episode(pt, donor, uid, **kw):
        return dict(PT_CODE=pt, DONOR_ID=donor, TRR_ID_CODE=uid, TX_DATE='01/01/2020', DATA_TRANSPLANT='Y', **kw)

    def recipient(**kw):
        return dict(AGE=50, GENDER='F', BMI_CALC=23, HGT_CM_CALC=165, WGT_KG_CALC=65,
                    AGE_DON=34, BMI_DON_CALC=26, CREAT_DON=0.9, **kw)

    def visit(i, day, creat, measured=True):
        d = date(2020, 1, 1) + timedelta(days=day)
        return dict(TRR_ID_CODE='t1', TRR_FOL_ID_CODE=f'f{i}', PT_CODE=4,
                    PX_STAT_DATE=d.strftime('%m/%d/%Y'), VAL_DT_TRF=d.strftime('%d%b%Y:00:00:00.000'),
                    MEASUREMENT_DATE=d.strftime('%m/%d/%Y') if measured else '',
                    PX_STAT='A', GRF_STAT='Y', STATUS_TRF='V', CREAT=creat, EJFRAC=55,
                    FEV=60, BMI=23, CHRONIC_DIAL='N', RENAL_TX='N')

    def waiting(i):
        d = date(2019, 10, 1) + timedelta(days=i)
        msg = d.strftime('%m/%d/%Y')
        return dict(WL_ID_CODE='wl1', CPRA=i, CURRTHERONDIALYSIS='N', CURRTHERMECHVENT='N',
                    CURRTHERDOBUTAMINE='N', CHG_DATE=msg, CHANGEDATE=msg,
                    CAPTURE_DATE=msg, RESULT_POSTED=(d + timedelta(days=1)).isoformat(), FORM_ID=f'w{i}')

    forms = [visit(0, 14, 1.0, False), visit(1, 60, 1.1), visit(2, 74, 2.0, False),
             visit(3, 91, 1.3), visit(4, 400, 1.2)]
    flags = {drug+'_MAINT_CUR': 0 for group in DRUGS.values() for drug in group.split()}
    imm = [dict(TRR_ID_CODE='t1', TRR_FOL_ID_CODE=rec['TRR_FOL_ID_CODE'], **flags) for rec in forms]
    imm[3]['PROGRAF_MAINT_CUR'] = 1
    donor = dict(AGE_DON=37, BMI_DON_CALC=25, GENDER_DON='M', NON_HRT_DON='Y',
                 HIST_HYPERTENS_DON='N', HIST_DIABETES_DON='1', HGT_CM_DON_CALC=170, WGT_KG_DON_CALC=75)
    return {
        'KIDPAN_DATA': _csv([
            episode(2, 101, 'k2', **recipient(DON_TY='C', ORGAN='KI', GTIME_KI=20, GSTATUS_KI=0)),
            episode(1, 101, 'k1', **recipient(DON_TY='C', ORGAN='KI', GTIME_KI=10, GSTATUS_KI=0)),
            episode(3, 102, 'k3', **recipient(DON_TY='L', ORGAN='KI', GTIME_KI=30, GSTATUS_KI=0)),
        ], BASE+COMMON+KIDNEY),
        'THORACIC_DATA': _csv([
            episode(4, 101, 't1', **recipient(DON_TY='C', ORGAN='HR', GTIME=700, GSTATUS=0,
                                              WL_ID_CODE='wl1', INIT_DATE='09/01/2019', PSTATUS=0)),
        ], BASE+COMMON+THORACIC),
        'LIVER_DATA': _csv([
            episode(1, 103, 'l1', **recipient(DON_TY='F', GTIME=15, GSTATUS=0)),
        ], BASE+COMMON+LIVER),
        'INTESTINE_DATA': _csv([episode(0, 102, 'i1'), episode(5, 700, 'i2')], BASE),
        'VCA_DATA': _csv([episode(0, 0, 'v1')], BASE),
        'VCA_DATA_NEW': _csv([episode(6, 700, 'v2')], BASE),
        'DECEASED_DONOR_DATA': _csv([dict(DONOR_ID=101, NUM_KI_TX=1, STATUS_DDR='V', CREAT_DON=1.1, **donor)]),
        'NON_RECOV_OPO_PTS': _csv([dict(DONOR_ID=601, NUM_KI_TX='', **donor)]),
        'NON_RECOV_DCD_MEASURES': _csv([], ['DONOR_ID','SYSTOLIC_PRESSURE','MEAN_PRESSURE','O2_SATURATION']),
        'NON_RECOV_INOTROPIC_MEDS': _csv([], ['DONOR_ID']),
        'LIVING_DONOR_DATA': _csv([dict(DONOR_ID=102, AGE_DON=30, GENDER='F', KI_CREAT_PREOP=1.,
                                       ORG_RECOVERY_DT='01/01/2020', POSTOP_TEST_DT='', KIDNEY_RECOV=1,
                                       PREDON_HGT=160, PREDON_WGT=55)]),
        'LIVING_DONOR_FOLLOWUP_DATA': _csv([dict(DONOR_ID=102, FOL_CD=10, CREAT=1.1, HYPERTENSION='N',
                                               PX_STAT_DT='01/01/2021', CREAT_DT='01/01/2021', STATUS_LDF='V')]),
        'KIDPAN_PRA_CROSSMATCH_DATA': _csv([
            dict(TRR_ID_CODE='k2', PT_CODE=2, ORGAN='KI', SERUM_DT_RECENT='12/27/2019', RESULT_POSTED='12/31/2019'),
            dict(TRR_ID_CODE='k1', PT_CODE=1, ORGAN='KI', SERUM_DT_RECENT='01/01/2020', RESULT_POSTED='01/01/2020'),
        ]),
        'THORACIC_MCS_DEVICE': _csv([dict(WL_ID_CODE='wl1', IMPLANT_DATE='12/25/2019')]),
        'THORACIC_ADDTL_HLA': _csv([], ['TRR_ID_CODE']),
        'THORACIC_IMMUNO_DISCHARGE_DATA': _csv([], ['TRR_ID_CODE']),
        'THORACIC_WLHISTORY_DATA': _csv([waiting(i) for i in range(35)]),
        'THORACIC_FOLLOWUP_DATA': _csv(forms),
        'THORACIC_IMMUNO_FOLLOWUP_DATA': _csv(imm),
    }


def _edges():
    pairs = [([2, 1, 3], [101, 101, 102]), ([4], [101]), ([1], [103]), ([0, 5], [102, 700]),
             ([0], [0]), ([6], [700])]
    return {n: (np.array(p), np.array(d)) for n, (p, d) in zip(KINDS, pairs)}


def _strata(edges):
    return {n: np.full(len(p), 100*i + 14) for i, (n, (p, _)) in enumerate(edges.items())}


def test_streaming_graph_matches_legacy_digest_and_tickets_in_archive_order(tmp_path):
    edges = _edges()
    strata = _strata(edges)
    expected, old = FoldLock.from_edges(edges, strata, 1729, 3)
    tables = [dict(name=n, recipient=p, donor=d, stratum=strata[n]) for n, (p, d) in edges.items()]
    actual, new = streaming_lock(tables, 1729, 3, work=tmp_path/'stream', chunk=2)
    assert actual == expected
    assert list(new) == list(old)
    for name in old:
        for got, want in zip(new[name], old[name]):
            assert_array_equal(got, want)


@pytest.fixture
def inputs(tmp_path):
    paths = [tmp_path/f'part{i}.zip' for i in range(4)]
    raw = list(_raw_tables().items())
    for i, path in enumerate(paths):
        with ZipFile(path, 'w', ZIP_DEFLATED) as archive:
            for name, text in raw[i::len(paths)]:
                archive.writestr(name+'.csv', text)
    aux = tmp_path/'aux.zip'
    with ZipFile(aux, 'w', ZIP_DEFLATED) as archive:
        archive.writestr('synthetic.csv', 'field\nsynthetic\n')
    work, cache = tmp_path/'work', tmp_path/'cache'
    work.mkdir()
    cache.mkdir()
    legacy = dict(seed=1729, folds=3, living_window_days=[200, 550], aux_cutoff_ordinal=20000,
                  thoracic_lab_horizon=365, thoracic_lab_window=90)
    cfg = {'registry': dict(clinical_clock_sensitivity=True, history_cap=32, era_breaks=[2015],
                            aux_clock_rules={}, baseline_control_clock=None,
                            waitlist_clock=dict(event='CAPTURE_DATE', available='RESULT_POSTED',
                                                evidence='Synthetic fixture', record_id='FORM_ID'),
                            verified_crossmatch_clock=dict(event='SERUM_DT_RECENT', available='RESULT_POSTED',
                                                           evidence='Synthetic fixture'),
                            cni=dict(horizon_days=365, baseline_max_age_days=365, doubling_ratio=2.,
                                     incident_lookback_days=365))}
    edges = _edges()
    _, tickets = FoldLock.from_edges(edges, _strata(edges), legacy['seed'], legacy['folds'])
    kg, kf = tickets[KINDS[0]]
    tg, tf = tickets[KINDS[1]]
    lg, lf = tickets[KINDS[2]]
    kidney_x = np.arange(84, dtype='f4').reshape(3, 28)
    kidney_x[:2, 5:8] = [1, 0, 0]
    kidney_x[:, 21:26] = [42, 1, 1, 0, 1]
    rg = max(g.max() for g, _ in tickets.values()) + 2
    old = np.full((1, 14), np.nan, dtype='f4')
    old[0, [0, 12, 13]] = [1.4, 1, 0]
    history = dict(seq_offsets=np.array([0, 1]), seq_days=np.array([-11.]), seq_values=old)
    studies = {
        'kidney_full': write_study(cache, 'kidney_full', kidney_x, kg, kf, time=[20, 10, 30], cause=[0, 0, 0]),
        'living_full': write_study(cache, 'living_full', np.arange(13)[None, :], kg[2:], kf[2:], time=[30], cause=[0]),
        'recovery_full': write_study(cache, 'recovery_full', np.zeros((2, 5)), [kg[0], rg], [kf[0], 0],
                                     binary=[[1, 1], [0, -1]]),
        'liver_full': write_study(cache, 'liver_full', np.arange(11)[None, :], lg, lf, time=[15], cause=[0]),
        'thoracic_cni': write_study(cache, 'thoracic_cni', np.arange(11)[None, :], tg, tf, binary=[1], lab=[0.2]),
    }
    for name, time in [('thoracic90', 310), ('thoracic365', 21)]:
        studies[name+'_full'] = write_study(cache, name+'_full', np.arange(22)[None, :], tg, tf, time=[time],
                                            cause=[0], history=history)
    manifest = dict(definition=registry._lock_definition(paths, aux, legacy), studies=studies)
    (cache/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return paths, aux, work, cache, legacy, cfg


def _staged():
    write = getattr(registry, 'write_registry_shards', None)
    assert callable(write), 'write_registry_shards audit admission is not implemented'
    return write


def _equal(actual, expected):
    assert actual.keys() == expected.keys()
    for key in expected:
        if isinstance(expected[key], dict):
            _equal(actual[key], expected[key])
        elif isinstance(expected[key], np.ndarray):
            assert actual[key].dtype == expected[key].dtype
            assert_array_equal(actual[key], expected[key])
        else:
            assert actual[key] == expected[key]


def _capture_shards(monkeypatch):
    captured, released = {}, []
    module = ModuleType('v7_sota.registry_shards')

    def write(work, lane, name, study):
        if lane == 'strict':
            assert all(ref() is None for ref in released), 'a previous family remains allocated'
            released.append(weakref.ref(study['donor']))
        assert (lane, name) not in captured

        def copy(value):
            if isinstance(value, dict):
                return {k: copy(v) for k, v in value.items()}
            return np.array(value) if isinstance(value, np.ndarray) else value

        captured[lane, name] = copy(study)
        return work/'shards'/lane/name/'manifest.json'

    module.write_study_shard = write
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return captured


@pytest.mark.parametrize('sensitivity', [True, False])
def test_staged_raw_replay_keeps_tickets_numeric_payloads_and_clocks_separate(inputs, monkeypatch, sensitivity):
    write = _staged()
    cfg = inputs[-1]
    cfg['registry']['clinical_clock_sensitivity'] = sensitivity
    old, expected_audit, expected_source = registry.open_registry(*inputs, full=True)
    shards = _capture_shards(monkeypatch)

    def no_full_member(*_args, **_kwargs):
        pytest.fail('CSV members must be projected via streaming handles')

    monkeypatch.setattr(ZipFile, 'read', no_full_member)
    checks = []
    audit, source = write(*inputs, guard=lambda *, force=False: checks.append(force))
    assert checks[0] and checks[-1] and len(checks) > 4
    assert audit == expected_audit
    assert source == expected_source
    expected_keys = {('strict', n) for n in registry.FAMILIES} | {('cni', 'cni_primary'), ('cni', 'cni_secondary')}
    if sensitivity:
        expected_keys |= {('date-proxy', n) for n in ('kidney', 'thoracic90', 'thoracic365')} | {('cni-proxy', 'cni_proxy')}
    assert set(shards) == expected_keys
    for family in registry.FAMILIES:
        expected = {k: v for k, v in old[family].items() if k not in {'clock_sensitivity', 'history_lanes'} and not k.startswith('seq_')}
        strict = shards['strict', family]
        fields = ARRAYS | {'donor', 'recipient', 'compat', 'residual_donor', 'residual_recipient', 'residual_compat', 'donor_status'}
        if family == 'kidney':
            fields |= {'donor_mass_kg'}
        if family.startswith('thoracic'):
            fields |= {'history_lanes'}
            history = old[family]['history_lanes']
            expected['history_lanes'] = {'strict': history['strict']}
            assert_array_equal(np.diff(strict['history_lanes']['strict']['seq_offsets']), [32])
            assert_array_equal(strict['history_lanes']['strict']['seq_values'][:, 8], np.arange(3, 35))
        assert set(strict) == fields
        _equal(strict, expected)
        if sensitivity and 'clock_sensitivity' in old[family]:
            proxy = dict(old[family]['clock_sensitivity'])
            if family.startswith('thoracic'):
                proxy['history_lanes'] = {'recorded': history['recorded']}
            _equal(shards['date-proxy', family], proxy)
    assert_array_equal(shards['strict', 'kidney']['time'], [20, 10, 30])
    assert_array_equal(shards['strict', 'kidney']['compat'][:, registry.COMPAT.index('flow_result')], [0., np.nan, np.nan])
    assert shards['cni', 'cni_primary']['x'][0, 5] == pytest.approx(1.1)
    _equal(shards['cni', 'cni_primary'], old['cni_primary'])
    _equal(shards['cni', 'cni_secondary'], old['cni_secondary'])
    if sensitivity:
        assert shards['cni-proxy', 'cni_proxy']['x'][0, 5] == pytest.approx(2.)
        _equal(shards['cni-proxy', 'cni_proxy'], old['cni_proxy'])
    assert not list(inputs[2].glob('.audit-lock-*'))


def test_changed_raw_inputs_stop_before_zip_open(inputs, monkeypatch):
    write = _staged()
    paths, *_ = inputs
    with paths[0].open('ab') as stream:
        stream.write(b'synthetic change after frozen manifest')

    def no_open(*_args, **_kwargs):
        pytest.fail('unverified archive was opened')

    monkeypatch.setattr(ZipFile, '__init__', no_open)
    _capture_shards(monkeypatch)
    with pytest.raises(ValueError, match='does not match'):
        write(*inputs, guard=lambda **_: None)


def test_stage_rejects_synced_option_before_hashing(inputs, monkeypatch):
    write = _staged()
    paths, aux, work, cache, legacy, cfg = inputs

    def no_hash(*_args, **_kwargs):
        pytest.fail('option path must be checked before reading input bytes')

    monkeypatch.setattr(registry, 'file_hash', no_hash)
    _capture_shards(monkeypatch)
    with pytest.raises(ValueError, match='OneDrive'):
        write(paths, aux.parent/'OneDrive'/'sentinel.zip', work, cache, legacy, cfg, guard=lambda **_: None)


def test_stage_cannot_write_shards_into_frozen_cache(inputs, monkeypatch):
    write = _staged()
    paths, aux, _, cache, legacy, cfg = inputs

    def no_hash(*_args, **_kwargs):
        pytest.fail('work and cache must be disjoint before reading input bytes')

    monkeypatch.setattr(registry, 'file_hash', no_hash)
    _capture_shards(monkeypatch)
    with pytest.raises(ValueError, match='disjoint'):
        write(paths, aux, cache, cache, legacy, cfg, guard=lambda **_: None)


def test_chunk_guard_failure_closes_zip_handles_and_discards_graph_scratch(inputs, monkeypatch):
    write = _staged()
    _capture_shards(monkeypatch)
    zips = []
    open_zip = ZipFile.__init__

    def tracked_zip(archive, *args, **kwargs):
        open_zip(archive, *args, **kwargs)
        zips.append(archive)

    def blocked(*, force=False):
        if zips and force:
            raise MemoryError('synthetic chunk guard stop')

    monkeypatch.setattr(ZipFile, '__init__', tracked_zip)
    with pytest.raises(MemoryError, match='synthetic chunk guard stop'):
        write(*inputs, guard=blocked)
    assert len(zips) == 4 and all(archive.fp is None for archive in zips)
    assert not list(inputs[2].glob('.audit-lock-*'))
