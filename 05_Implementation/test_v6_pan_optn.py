import importlib
import importlib.util
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


def module(name):
    assert importlib.util.find_spec('v6_pan_optn') is not None, 'v6 package not implemented'
    assert importlib.util.find_spec(f'v6_pan_optn.{name}') is not None, f'{name} not implemented'
    return importlib.import_module(f'v6_pan_optn.{name}')


def star_parts(tmp_path, duplicate=False, wrong_count=False, bom=True):
    manifest = 'source_folder,dat_file,csv_file,rows,columns,status,message\n'
    names = ('ONE.csv', 'TWO.csv', 'THREE.csv', 'FOUR.csv')
    manifest += ''.join(f'x,{n[:-4]}.DAT,{n},{3 if wrong_count and j == 0 else 2},2,OK,\n'
                        for j, n in enumerate(names))
    paths = [tmp_path / f'p{j}.zip' for j in range(4)]
    for j, (path, name) in enumerate(zip(paths, names)):
        with zipfile.ZipFile(path, 'w') as archive:
            if j == 0:
                archive.writestr('conversion_manifest.csv', manifest.encode('utf-8-sig'))
                archive.writestr('missing_dat_files.csv', 'folder,schema_file,expected_dat_file\nx,x,LABS.DAT\n'.encode('utf-8-sig'))
            archive.writestr('nested/' + (names[0] if duplicate and j == 1 else name),
                             'DONOR_ID,KDPI\n001,70%\n002,.\n'.encode('utf-8-sig' if bom else 'utf-8'))
    return paths


def test_bom_first_key_and_actual_manifest_recount(tmp_path):
    export = module('archives').StarExport(star_parts(tmp_path))
    with export:
        out = export.inventory(recount=True)
        assert out['actual_rows'] == out['manifest_rows'] == 8
        assert out['bom_files'] == 6
        assert out['absent_dat'] == ['LABS.DAT']
        records = list(export.frames('ONE.csv', ['DONOR_ID', 'KDPI'], 1))
        assert records[0].iloc[0].to_dict() == {'DONOR_ID': '001', 'KDPI': '70%'}


@pytest.mark.parametrize('switch', ['duplicate', 'wrong_count'])
def test_mismatched_export_aborts_before_modeling(tmp_path, switch):
    p = star_parts(tmp_path, **{switch: True})
    with pytest.raises(ValueError):
        with module('archives').StarExport(p) as export:
            export.inventory(recount=True)


def test_count_bom_not_a_first_column_heuristic(tmp_path):
    with module('archives').StarExport(star_parts(tmp_path, bom=False)) as export:
        assert export.inventory(recount=False)['bom_files'] == 2


def test_graph_transitivity_and_key_namespaces():
    pt = ['a', 'b', 'b', 'c', 'd', '', '', 'x']
    donor = ['u', 'u', 'v', 'v', '', 'w', '', 'd']
    group = module('contracts').components(pt, donor)
    assert len(set(group[:4])) == 1
    assert len(set(group[[0, 4, 5, 7]])) == 4
    assert group[6] == -1


def test_folds_dispatch_all_rows_without_link_leakage():
    c = module('contracts')
    g = np.repeat(np.arange(55), 2)
    strata = np.arange(110) % 3
    folds = c.assign_folds(g, strata, 1729, 5)
    assert np.array_equal(folds[::2], folds[1::2])
    assert set(folds) == set(range(5))
    for f in range(5):
        p, a, t = c.fold_split(folds, f, 5)
        assert len(p) + len(a) + len(t) == 110
        assert not (set(g[p]) & set(g[a]) or set(g[a]) & set(g[t]) or set(g[p]) & set(g[t]))


def test_late_measurement_and_late_validation_cannot_affect_history():
    f = module('contracts').available_prefix
    form = np.array([10., 19., 12., 20., 15., 16.])
    validate = np.array([11., 21., 18., 20., np.nan, 13.])
    measure = np.array([np.nan, 17., 25., 20., 15., 16.])
    np.testing.assert_array_equal(f(form, validate, measure, 20.), [True, False, False, True, False, False])


def test_reporting_is_not_zero_exposure():
    c = module('contracts')
    x = c.drug_state(np.array([['.', '.'], ['0', '0'], ['0', '.'], ['1', '.'], ['', '1']]))
    np.testing.assert_array_equal(x, [-1, 0, -1, 1, 1])


def test_percent_conversion_does_not_parse_bad_or_out_of_range():
    import pandas as pd
    c = module('contracts')
    np.testing.assert_allclose(c.kdpi(pd.Series(['70%', '0%', '100%', '55', '105%', '.'])),
                               [70, 0, 100, np.nan, np.nan, np.nan], equal_nan=True)


def test_kidney_events_keep_day_zero_but_not_unknown_cause():
    c = module('contracts')
    cause = c.kidney_cause([0, 5, 5, -1, 4, 5, 4], [1, 1, 0, 1, 1, 1, 2], ['N','Y','','N','.','','N'])
    np.testing.assert_array_equal(cause, [1, 2, 0, -1, -1, -1, -1])


def test_egfr_and_bsa_reference_values():
    m = module('maths')
    e = m.egfr_2021(np.array([0.7, 0.9, 1.2, 1.1]), np.array([50, 50, 17, 70]), np.array([1, 0, 0, np.nan]))
    assert e[0] == pytest.approx(142 * 0.9938 ** 50 * 1.012)
    assert e[1] == pytest.approx(142 * 0.9938 ** 50)
    assert np.isnan(e[2:]).all()
    assert m.bsa_m2(np.array([180.]), np.array([80.]))[0] == pytest.approx(2.)


def test_cif_conserves_probability_and_holds_at_zero_rates():
    m = module('maths')
    s, cif = m.trajectory(np.array([[[0., 0.], [.1, .2]]]), [0, 2, 7], [0, 2, 3, 7])
    np.testing.assert_allclose(s[0], [1, 1, np.exp(-.3), np.exp(-1.5)])
    np.testing.assert_allclose(cif[0, -1], (1 - np.exp(-1.5)) * np.array([1/3, 2/3]))
    np.testing.assert_allclose(s + cif.sum(-1), 1.)
    assert (np.diff(cif, axis=1) >= 0).all()


def test_nll_same_day_and_capped_event_convention():
    r = np.broadcast_to([[[.2, .1], [.3, .1]]], (4, 2, 2))
    nll = module('maths').competing_nll(r, [0., 2., 4.], [0., 2., 4., 5.], [1, 2, 1, 1])
    np.testing.assert_allclose(nll, [-np.log(.2), .6-np.log(.1), 1.4-np.log(.3), 1.4])


def test_ipcw_uses_left_limit_for_events_and_competitors_are_controls():
    m = module('maths')
    km = m.CensorKM.fit([1., 2., 2., 3.], [0, 0, 1, 2])
    y, weight = m.horizon_status([1., 2., 2., 3., 4.], [0, 1, 2, 0, 1], 2, km)
    np.testing.assert_array_equal(y, [-1, 1, 0, 0, 0])
    np.testing.assert_allclose(weight, [0., 4/3, 4/3, 2., 2.])


def test_censoring_exactly_at_horizon_is_not_observed_failure_free_after_horizon():
    m = module('maths')
    km = m.CensorKM.fit([1., 4., 5.],[0,1,0])
    y,w = m.horizon_status([2., 2., 3.], [0,1,0], 2,km)
    assert y.tolist() == [-1,1,0]
    assert w[0] == 0.


def test_nine_calibration_components_are_needed_at_90_percent():
    m = module('maths')
    assert m.component_rank(np.arange(18.), np.repeat(np.arange(9), 2), .1) == 17.
    assert np.isposinf(m.component_rank(np.arange(18.), np.repeat(np.arange(9), 2) // 2, .1))


def test_bounded_cqr_cannot_recreate_expm1_tail_or_drop_sparse_cases():
    m = module('maths')
    ylo, yhi = m.cqr_interval([1.], [2.], [1e300], 1., (0., 25.))
    np.testing.assert_array_equal([ylo[0], yhi[0]], [0., 25.])
    ylo, yhi = m.cqr_interval([1.], [2.], [.1], np.inf, (0., 25.))
    np.testing.assert_array_equal([ylo[0], yhi[0]], [0., 25.])


def test_competing_risk_attainable_coverage_does_not_hide_early_censoring():
    m = module('maths')
    assert m.coverage_bounds([1, 2, 3, 2], [1, 2, 0, 0], [2, 8, 3, 4]) == (.5, .75)


def test_power_path_is_closed_and_zero_safe():
    g = module('geometry')
    np.testing.assert_allclose(g.power_path([1., 0.], [0., 1.], .25, .5), [.9, .1])
    np.testing.assert_allclose(g.power_path([1., 0.], [0., 1.], 0., .25), [1., 0.])
    np.testing.assert_allclose(g.power_path([1., 0.], [0., 1.], 1., .25), [0., 1.])


def test_weighted_tv_anchor_objective_matches_independent_lp():
    from scipy.optimize import linprog
    g = module('geometry')
    p = np.array([[.1,.7,.2],[.5,.5,0],[.4,.1,.5],[0,0,1.]])
    w = np.array([1,2,3,2], float)
    n,d = p.shape
    b = np.tile(np.eye(d), (n,1))
    lp = linprog(np.r_[np.zeros(d), np.repeat(w, d)], A_ub=np.block([[b,-np.eye(n*d)],[-b,-np.eye(n*d)]]),
                 b_ub=np.r_[p.ravel(),-p.ravel()], A_eq=[np.r_[np.ones(d), np.zeros(n*d)]], b_eq=[1.])
    q = g.tv_anchor(p,w)
    assert q.sum() == pytest.approx(1.)
    assert np.dot(w, np.abs(p-q).sum(axis=1)) == pytest.approx(lp.fun)


def test_unsafe_public_rows_cannot_be_published():
    r = module('release')
    with pytest.raises(ValueError):
        r.validate_result({'schema': 'pan-optn-v6', 'stage': 'cpu', 'cohorts': {'kidney': {'rows': [[1, 2]]}}})
    with pytest.raises(ValueError):
        r.validate_result({'schema': 'pan-optn-v6', 'stage': 'a100', 'status': 'verified', 'cohorts': {}})


def test_private_workdir_rejects_sync_or_project_paths(tmp_path):
    a = module('archives')
    root = tmp_path / 'research'
    for path in [root, root / 'cache', tmp_path / 'OneDrive - Work' / 'cache']:
        with pytest.raises(ValueError):
            a.private_dir(path, root)


@pytest.mark.parametrize('table,fields', [('THORACIC_DATA','THORACIC'),('LIVER_DATA','LIVER')])
def test_inception_decodes_simultaneous_kidney_registry_flags(table, fields):
    import pandas as pd
    from types import SimpleNamespace
    st = module('star_data')
    flags = ['R','L','E','B','Y','','N','.']
    def frames(name, columns, chunksize):
        assert name==table+'.csv' and 'TXKID' in getattr(st,fields)
        data = {name:['']*len(flags) for name in columns}
        data.update(DATA_TRANSPLANT=['Y']*len(flags), TRR_ID_CODE=['T'+str(i) for i in range(len(flags))],
                    TX_DATE=['01/03/2020']*len(flags), TXKID=flags)
        yield pd.DataFrame(data)
    data,_ = st.inception(SimpleNamespace(frames=frames),table)
    assert data['simultaneous'].tolist() == [True]*5 + [False]*3


def test_explicit_first_event_and_lab_capture_respect_terminal_date():
    day = np.array([10, 95, 160, 240, 100, 0, 95, 250.])
    ep = np.array([0, 0, 0, 0, 1, 2, 2, 2])
    report = np.array([0, 0, 0, 1, 1, -1, 1, 0])
    result = module('star_data').thoracic_targets(
        np.array([90., 90., 90.]), np.array([240., 230., 280.]), np.array([1, 0, 0]),
        ep, day, day + 1., day, np.ones(8, bool), report, np.arange(1., 9.), 75., 15.)
    assert result['cause'].tolist() == [2, 1, 1]
    assert result['time'].tolist() == [150., 10., 5.]
    assert result['lab'][0] == 3.


def test_cni_retains_next_visit_missing_lab_for_capture_model():
    th = {'terminal':np.array([365.]),'age':np.array([55.]),'female':np.array([1.]),'year':np.array([2010.]),
          'organ':np.array([1]),'tx':np.array([0.]),'vad':np.array([0.]),'dial':np.array([0.])}
    a = {'episode':np.array([0,0]),'alive':np.array([True,True]),'ready':np.array([31.,91.]),'day':np.array([30.,90.]),
         'scr':np.array([1.4,np.nan]),'tac':np.array([1,0]),'csa':np.array([0,1]),'mtor':np.array([0,0]),
         'bela':np.array([0,0]),'bmi':np.array([25.,25.])}
    ep,x,treat,y = module('star_data').cni_next_visit(th,a,180.)
    assert ep.tolist() == [0] and treat.tolist() == [1]
    assert len(y)==1 and np.isnan(y[0])


def test_pair_builder_never_uses_outcomes_or_triple_donors():
    fn = module('star_data').exact_pairs
    got = fn(np.array([7, 6, 7, 6, 5, 5, 5, 8, 8, 0]), np.arange(1, 11), np.ones(10, bool), np.ones(10, bool))
    assert sorted(tuple(x) for x in got.tolist()) == [(0, 2), (1, 3), (7, 8)]


def test_lab_remains_admitted_when_the_renal_followup_status_is_missing():
    r = module('star_data').thoracic_targets(np.array([90.]),np.array([400.]),np.array([0]),np.array([0]),
                                           np.array([160.]),np.array([161.]),np.array([160.]),np.array([True]),
                                           np.array([-1]),np.array([1.3]),70.,1.)
    assert r['admitted'].tolist() == [True]
    assert r['cause'].tolist() == [-1]
    assert r['lab'][0] == pytest.approx(1.3)


def test_mate_pair_excludes_third_kidney_bearing_case_before_ki_eligibility():
    f = module('star_data').exact_pairs
    donor = np.array([1,1,1,2,2])
    ids = np.arange(1,6)
    kidneys = np.ones(5,bool)
    ki = np.array([1,1,0,1,1],bool)
    assert f(donor,ids,kidneys,ki).tolist() == [[3,4]]


def test_release_rejects_hidden_records_and_missing_gpu_seed_ledger():
    r = module('release')
    basic = {'schema':'pan-optn-v6','stage':'cpu','status':'partial','cohorts':{
        'GSE131179':{'status':'measured','specimens':34,'unlisted':[{'subject':123,'result':2}]}}}
    with pytest.raises(ValueError):
        r.validate_result(basic)
    fake = {'schema':'pan-optn-v6','stage':'a100','status':'completed','cohorts':{'kidney':{'status':'measured','n':100}}}
    with pytest.raises(ValueError):
        r.validate_result(fake)


def test_torch_short_batch_does_not_lower_next_batch_capacity():
    if importlib.util.find_spec('torch') is None:
        pytest.skip('requires the separate PyTorch interpreter')
    import torch
    e = module('torch_engine')
    m = e.RiskNet(2,0,8,1,1,0,0)
    o = torch.optim.AdamW(m.parameters(),lr=.01)
    batch = {'x':torch.ones(1,2,2),'mask':torch.tensor([[True,False]]),'time':torch.tensor([[3.,0.]]),
             'event':torch.tensor([[1,-1]]),'lab':torch.empty(1,2,0),'binary':torch.empty(1,2,0)}
    assert e.update(m,o,batch,torch.tensor([0.,5.]),365.,.25,8,False)==8


def test_target_day_borrowing_respects_closed_simplex():
    m = module('public')
    p = np.array([[1., 0.], [.1, .9], [0., 1.]])
    day = np.array([5., 20., 20.])
    model = m.CompositionFit(p, np.array([0, 1, 2]), day, (1., .25, 2, False))
    pred = model.predict(np.array([[1., 0.]]), np.array([5.]), np.array([20.]))[0]
    assert pred.sum() == pytest.approx(1.)
    assert pred[1] > .5


def test_exact_atlas_uses_frozen_clock_and_destination_median():
    from simplex_duality_v4 import GRID, atlas, score_rows
    u = module('public')
    p = np.array([[.7,.3],[.4,.6],[.8,.2],[.2,.8],[.9,.1],[.5,.5]])
    g = np.repeat(np.arange(3),2)
    t = np.tile([5.,20.],3)
    key = GRID.index(('exact_median',0))
    f = u.ExactAtlasFit(p[:4],g[:4],t[:4],key)
    actual = u._forecast_rows(f,p[4:],g[4:],t[4:])[0]
    expected = score_rows(p[4:],g[4:],t[4:],atlas(p[:4],g[:4],t[:4],False)[0],{'selected':key})
    assert actual.tolist() == pytest.approx(expected.selected_TV.tolist())


def test_origin_conditioned_atlas_accepts_more_than_two_training_edges():
    p = np.tile([[.8,.2],[.2,.8]],(5,1))
    m = module('public').ExactAtlasFit(p,np.repeat(np.arange(5),2),np.tile([5.,20.],5),5,.35)
    q = m.predict(p[:1],np.array([5.]),np.array([20.]))
    assert q.sum()==pytest.approx(1.) and q[0,1]>.2


def test_drift_scale_learns_from_proper_residuals_not_lag_formula():
    p = module('public')
    x = np.array([[0.,1.,0.],[1.,1.,0.],[0.,1.,0.],[1.,1.,0.],[0.,1.,0.],[1.,1.,0.]])
    g = np.repeat(np.arange(3),2)
    fn = p.drift_scale(x,np.tile([.1,.7],3),g,.1)
    assert fn(x)[0] < fn(x)[1] and np.isfinite(fn(x)).all()


def test_smooth_diagnostic_weights_have_no_hard_drop():
    d = module('public')
    w = d.diagnostic_weights(np.array([[.0,-.1,.10],[.0,-.1,.12],[.0,-.1,-.02]]),[.5,.25,.25],.035)
    assert w.sum() == pytest.approx(1.)
    assert (w>0).all() and w[2]>w[0]>w[1]


def test_ragged_histories_cut_by_availability_and_preserve_requested_case_order():
    module('registry_inputs')
    from v6_pan_optn.registry_inputs import ragged_history, gather_history
    a = (np.array([0,1,0,0]),np.array([1.,2.,5.,4.]),np.array([2.,3.,9.,4.]),np.array([[1.],[2.],[9.],[4.]]))
    b = (np.array([0]),np.array([1.5]),np.array([2.5]),np.array([[5.,7.]]))
    out = ragged_history([a,b],np.array([6.,4.,5.]),np.array([1,0,2]),2)
    assert out['seq_offsets'].tolist()==[0,1,3,3]
    assert out['seq_days'].tolist()==[-1.,-3.5,-2.]
    np.testing.assert_equal(out['seq_values'][0],[2.,np.nan,np.nan,1.,0.])
    np.testing.assert_equal(out['seq_values'][1],[np.nan,5.,7.,0.,1.])
    v,d,m = gather_history(out,np.array([[1,-1],[0,2]]))
    assert d[0,0].tolist() == [-3.5,-2.]
    assert m.tolist() == [[[True,True],[False,False]],[[True,False],[False,False]]]


def test_waitlist_joins_unique_listings_and_requires_observed_pre_tx_clock():
    import pandas as pd
    from types import SimpleNamespace
    from v6_pan_optn.registry_inputs import thoracic_inputs
    th={'wl':np.array([b'W1',b'W2',b'W2']),'uid':np.array([b'R1',b'R2',b'R3']),
        'listed':np.array([0.,0.,0.]),'tx':np.array([10.,10.,10.])}
    def frames(name,columns,chunksize):
        if name=='THORACIC_WLHISTORY_DATA.csv':
            d = {k:['']*4 for k in columns}
            d.update(WL_ID_CODE=['W1','W1','W1','W2'],CHG_DATE=['01/03/1970']*4,
                     CHANGEDATE=['01/04/1970','01/20/1970','','01/04/1970'],CPRA=['20','90','60','50'])
            yield pd.DataFrame(d)
        else:
            yield pd.DataFrame({k:pd.Series([],dtype=str) for k in columns})
    forms = {k:np.array([v]) for k,v in {'episode':0,'alive':True,'day':12.,'ready':14.,'scr':1.,'bmi':25.,
              'ef':.6,'fev':np.nan,'tac':1,'csa':-1,'mtor':0,'bela':-1}.items()}
    series,audit=thoracic_inputs(SimpleNamespace(frames=frames),th,forms)
    assert series[1][0].tolist()==[0]
    assert series[1][2].tolist()==[3.]
    assert series[1][3][0,0]==20
    assert audit['waitlist']['availability_proxy_admitted']==1


@pytest.mark.parametrize('date,expected_day',[('01/03/1970',2.),('02/31/1970',np.nan)])
def test_clock_days_preserves_fractional_precision_across_formats(date,expected_day):
    import pandas as pd
    dates = pd.Series([date,'02JAN1970:01:02:03.123456','.'])
    got = module('registry_inputs').clock_days(dates)
    expected = [expected_day,1.+(3600+120+3.123456)/86400,np.nan]
    assert got.dtype == np.float64
    np.testing.assert_allclose(got,expected,rtol=0,atol=1e-12,equal_nan=True)


def test_crossmatch_uses_specimen_time_not_trr_qa_time():
    import pandas as pd
    from types import SimpleNamespace
    def frames(name,columns,chunksize):
        d={c:['']*4 for c in columns}
        d.update(TRR_ID_CODE=['T1','T2','T3','T4'],PRA1=['70%','15','100','80'],
                 SERUM_DT_RECENT=['01/03/1970','01/09/1970','01/10/1970',''],
                 T_CELL_DONE_XMAT_FLOW_CYTOMETRY=['Y']*4,CTECH1=['FLOW']*4,
                 CRES1=['','weak positive','positive','positive'])
        yield pd.DataFrame(d)
    k={'uid':np.array([b'T1',b'T2',b'T3',b'T4']),'tx':np.full(4,8.),
       'trr_validated':np.array([12.,np.nan,5.,5.])}
    x,counts=module('star_data').kidney_crossmatch(SimpleNamespace(frames=frames),k)
    assert x[0,0]==70 and x[0,1]==1 and np.isnan(x[0,3])
    assert x[1,3]==1 and np.isnan(x[2:]).all()
    assert counts['linked']==4 and counts['serum_clock_observed']==3
    assert counts['pre_tx_specimen']==2 and counts['strictly_pre_tx_validated']==2


def test_crossmatch_recognizes_anti_globulin_results():
    import pandas as pd
    from types import SimpleNamespace
    def frames(name,columns,chunksize):
        d={c:['']*2 for c in columns}
        d.update(TRR_ID_CODE=['T1','T2'],SERUM_DT_RECENT=['01/03/1970']*2,
                 CTECH1=['ANTI-GLOBULIN']*2,CRES1=['positive','negative'])
        yield pd.DataFrame(d)
    k={'uid':np.array([b'T1',b'T2']),'tx':np.full(2,8.),'trr_validated':np.full(2,5.)}
    x,counts=module('star_data').kidney_crossmatch(SimpleNamespace(frames=frames),k)
    np.testing.assert_array_equal(x[:,4],[1.,0.])
    assert counts['known_ahg_results_with_proxy']==2


def test_deceased_donor_admission_uses_status_not_ddr_qa_date():
    import pandas as pd
    from types import SimpleNamespace
    def frames(name,columns,chunksize):
        d={c:['']*4 for c in columns}
        d.update(DONOR_ID=['1','2','3','4'],STATUS_DDR=['V','V','V','P'],
                 VAL_DT_DDR=['01/20/1970','01/02/1970','.','01/02/1970'],
                 NON_HRT_DON=['Y','N','Y','Y'])
        yield pd.DataFrame(d)
    k={'donor':np.array([1,2,3,4,2,999]),'don_ty':np.array([0,0,0,0,1,0]),'tx':np.full(6,8.)}
    x,counts=module('registry_inputs').deceased_donor_inputs(SimpleNamespace(frames=frames),k)
    np.testing.assert_equal(x[:,0],[1.,0.,1.,np.nan,np.nan,np.nan])
    assert counts['verified_keys_linked']==4 and counts['validated_procurement_links']==3
    assert counts['strictly_pre_tx_validated']==1


@pytest.mark.parametrize('path',['procurement','recovery'])
def test_donor_diabetes_history_decodes_optn_numeric_codes(path):
    import pandas as pd
    from types import SimpleNamespace
    codes = ['1','2','3','4','5','998','.','Y','N']
    n = len(codes)
    def frames(name,columns,chunksize):
        if name not in ('DECEASED_DONOR_DATA.csv','NON_RECOV_OPO_PTS.csv'):
            yield pd.DataFrame({c:pd.Series([],dtype=str) for c in columns})
            return
        start = 1 if name=='DECEASED_DONOR_DATA.csv' else n+1
        d={c:['']*n for c in columns}
        d.update(DONOR_ID=[str(j) for j in range(start,start+n)],HIST_DIABETES_DON=codes)
        if path=='procurement':
            d.update(STATUS_DDR=['V']*n,VAL_DT_DDR=['01/02/1970']*n)
        yield pd.DataFrame(d)
    export = SimpleNamespace(frames=frames)
    expected = [0.]+[1.]*4+[np.nan]*4
    k = {'donor':np.arange(1,n+1),'don_ty':np.zeros(n),'tx':np.full(n,8.)}
    if path=='procurement':
        x,_ = module('registry_inputs').deceased_donor_inputs(export,k)
        np.testing.assert_equal(x[:,2],expected)
    else:
        _,_,x,_ = module('cache').donor_pools(export,k,k,k)
        np.testing.assert_equal(x[:,4],expected*2)


def test_causal_encoder_masks_future_padding_and_exposes_finite_gradients():
    if importlib.util.find_spec('torch') is None:
        pytest.skip('requires the separate PyTorch interpreter')
    import torch
    mod = module('torch_engine')
    torch.manual_seed(6)
    e = mod.CausalRectilinearSequenceEncoder(2,6,365.).double()
    x = torch.tensor([[[.1,.2],[1.,2.],[3.,9.]],[[.7,.6],[7.,8.],[0.,9.]]],dtype=torch.float64,requires_grad=True)
    days = torch.tensor([[-40.,-10.,8.],[-20.,5.,6.]],dtype=torch.float64)
    mask = torch.tensor([[1,1,1],[0,0,0]],dtype=torch.bool)
    y = e(x,days,mask)
    changed = x.detach().clone(); changed[0,2]=5e5; changed[1]=float('nan')
    torch.testing.assert_close(y,e(changed,days,mask),rtol=0,atol=0)
    assert not torch.count_nonzero(y[1])
    y.square().sum().backward()
    assert torch.isfinite(x.grad).all() and not torch.count_nonzero(x.grad[0,2])


def test_aiptw_uses_augmented_capture_weights_and_unknown_outcomes_stay_unknown():
    e = module('experiments')
    y = np.array([3.,np.nan,1.,4.])
    a = np.array([1,1,0,0])
    p = np.full(4,.5)
    got = e.augmented_arm(y,a==1,p,np.full(4,.5),np.full(4,2.))
    np.testing.assert_allclose(got,[6.,2.,2.,2.])
    lo,hi = e.manski_binary(np.array([1.,0.,np.nan,np.nan]))
    assert (lo,hi)==(.25,.75)


def test_thoracic_sequence_gate_rejects_missing_and_empty_proper_history():
    e = module('experiments')
    with pytest.raises(ValueError,match='sequence'):
        e._sequence_support({},np.array([0,1]),True)
    s = {'seq_offsets':np.array([0,0,0,4]),'seq_values':np.ones((4,2))}
    with pytest.raises(ValueError,match='sequence'):
        e._sequence_support(s,np.array([0,1]),True)
    keep, counts = e._sequence_support(s,np.array([0,2]),True)
    assert keep.tolist()==[True]*4 and counts==(4,1)


def test_thoracic_forms_require_alive_patient_and_functioning_graft():
    import pandas as pd
    from types import SimpleNamespace
    m = module('star_data')
    th = {'uid':np.array([b'T1']),'pt':np.array([1]),'tx':np.array([0.]),'organ':np.array([1])}
    drug_cols = [name+'_MAINT_CUR' for drugs in m.DRUGS.values() for name in drugs.split()]
    def frames(table,cols,size):
        f = {k:['']*4 for k in cols}
        f.update(TRR_ID_CODE=['T1']*4,TRR_FOL_ID_CODE=['F1','F2','F3','F4'])
        if table=='THORACIC_FOLLOWUP_DATA.csv':
            f.update(PT_CODE=['1']*4,PX_STAT_DATE=['01/07/1970']*4,
                     VAL_DT_TRF=['08JAN1970:00:00:00.000']*4,STATUS_TRF=['V']*4,
                     PX_STAT=['A','A','D','A'],GRF_STAT=['Y','N','Y','F'])
        yield pd.DataFrame(f)
    forms,_ = m.thoracic_forms(SimpleNamespace(frames=frames,header=lambda name:drug_cols),th)
    assert forms['alive'].tolist()==[True,False,False,False]


def test_empty_drug_lab_group_reports_null_not_nonfinite_json():
    from types import SimpleNamespace
    import pandas as pd
    m=module('star_data')
    t={'uid':np.array([b'T1']),'pt':np.array([1]),'tx':np.array([0.]),'organ':np.array([1])}
    drug_cols=[drug+'_MAINT_CUR' for names in m.DRUGS.values() for drug in names.split()]
    def frames(table,cols,size):
        f={k:[''] for k in cols}
        f.update(TRR_ID_CODE=['T1'],TRR_FOL_ID_CODE=['F1'])
        if table=='THORACIC_FOLLOWUP_DATA.csv':
            f.update(PT_CODE=['1'],PX_STAT_DATE=['01/07/1970'],VAL_DT_TRF=['08JAN1970:00:00:00.000'],
                     STATUS_TRF=['V'],PX_STAT=['A'],GRF_STAT=['F'])
        else:
            f[drug_cols[0]]=['1']
        yield pd.DataFrame(f)
    _,audit=m.thoracic_forms(SimpleNamespace(frames=frames,header=lambda n:drug_cols),t)
    assert audit['tac']['scr_observed']==0 and audit['tac']['median_scr'] is None


def test_a100_evaluation_reuses_comparators_and_scores_averaged_predictions(monkeypatch,tmp_path):
    if importlib.util.find_spec('torch') is None:
        pytest.skip('requires torch runner imports')
    import torch
    e,t = module('experiments'),module('torch_engine')
    calls = []
    def base(x,z,y,weights,ev,ez):
        calls.append(len(y))
        return np.full(len(ev),.3),np.full(len(ev),.7)
    def fitted(study,proper,predict,scaler,knots,causes,donor,config,seed,path,provenance,device,bf16,**kwargs):
        n = len(predict)
        return np.full((n,1,1),.1),np.full((n,1),.2 if seed==1 else .8),np.empty((n,0,3))
    monkeypatch.setattr(e,'_class_models',base)
    monkeypatch.setattr(t,'fit_predict',fitted)
    n=40
    y=np.tile([0,1],n//2)
    study = {'x':np.ones((n,1),'f4'),'group':np.repeat(np.arange(n//2),2),'fold':np.repeat(np.arange(n//2)%5,2),
             'time':np.where(y,1.,6.),'cause':y,'binary':y[:,None],'lab':np.empty((n,0)),'pair':np.full(n,-1)}
    out = e.evaluate(study,{'folds':5,'censor_min_support':.05,'torch':{}},[0.,6.],[3],
                     gpu=(tmp_path,[],torch.device('cpu'),False,[1,2],0,1))
    assert len(calls)==10
    ensembled = out['ensemble']['binary']['endpoint1']['neural']['hajek_brier']
    seed_mean = out['seed_mean']['binary']['endpoint1']['hajek_brier']
    assert ensembled==pytest.approx(.25) and seed_mean==pytest.approx(.34)


@pytest.mark.parametrize('all_missing', [False, True], ids=['empty-column', 'all-empty'])
def test_class_models_handle_unobserved_training_columns(all_missing):
    y = np.repeat([0, 1], [60, 80])
    weights = np.where(y == 1, 2., 1.)
    x = np.full((len(y), 2), np.nan)
    if not all_missing:
        x[1:, 1] = y[1:]
    test_x = np.array([[11., 0.], [22., 1.], [33., 0.]])
    test_z = np.array([[1.], [0.], [1.]])
    linear, boosting = module('experiments')._class_models(x, y[:, None], y, weights, test_x, test_z)
    assert linear.shape == boosting.shape == (3,)
    assert 0 < linear[1] < linear[0] == linear[2] < 1
    if all_missing:
        np.testing.assert_allclose(boosting, np.full(3, 8 / 11))
    else:
        assert 0 < boosting[0] == boosting[2] < boosting[1] < 1


@pytest.mark.parametrize('all_missing', [False, True], ids=['empty-column', 'all-empty'])
def test_lab_estimator_handles_unobserved_training_columns(all_missing):
    y = np.repeat([1., 3.], [60, 80])
    x = np.full((len(y), 2), np.nan)
    if not all_missing:
        x[1:, 1] = y[1:]
    eval_x = np.array([[11., 1.], [22., 3.], [33., 1.]])
    q = module('experiments')._lab_estimator(x, y, eval_x, {})
    assert q.shape == (3, 3) and np.isfinite(q).all()
    assert (np.diff(q, axis=1) >= 0).all()
    if all_missing:
        np.testing.assert_allclose(q, [[1., 3., 3.]] * 3)
    else:
        assert q[0, 1] < q[1, 1]
        np.testing.assert_array_equal(q[0], q[2])


def test_unknown_survival_labels_cannot_improve_horizon_brier():
    e = module('experiments')
    y = np.array([1, 0, -1])
    r = e.horizon_metrics(y, np.array([.5, .5, .99]), np.array([1., 2., 0.]))
    assert r['ipcw_brier'] == pytest.approx(.25)
    assert r['auc'] == pytest.approx(.5)
    assert r['unknown'] == 1


def test_binary_mate_logit_contrast_cancels_shared_donor_branch():
    if importlib.util.find_spec('torch') is None:
        pytest.skip('requires the separate PyTorch interpreter')
    import torch
    torch.manual_seed(8)
    engine = module('torch_engine')
    net = engine.RiskNet(3, 1, 8, 2, 2, 1, 0).double()
    x = torch.tensor([[.0, .25, .85], [.0, .75, .15], [2., .25, .85], [2., .75, .15]], dtype=torch.float64)
    logits = net.decode(net(x), 365.)[1].flatten()
    torch.testing.assert_close(logits[0]-logits[1], logits[2]-logits[3], rtol=0, atol=1e-12)


def test_torch_real_training_and_replay_keep_case_alignment(tmp_path):
    if importlib.util.find_spec('torch') is None:
        pytest.skip('requires the separate PyTorch interpreter')
    import torch
    go = module('torch_engine')
    e = module('experiments')
    x = np.arange(18,dtype='f4').reshape(6,3)/10
    x[2,0] = np.nan
    study = {'x':x,'pair':np.array([10,10,-1,-1,11,11]),'binary':np.array([[1],[0],[1],[-1],[0],[1]]),
             'lab':np.array([[1.],[1.1],[np.nan],[1.3],[.8],[.9]]),'time':np.array([0.,5.,4.,np.nan,3.,4.]),
             'cause':np.array([1,0,2,-1,0,1])}
    study.update(seq_offsets=np.array([0,2,2,3,4,4,5]),seq_values=np.array([[1.],[2.],[np.nan],[3.],[4.]],'f4'),
                 seq_days=np.array([-5.,-1.,-1.,0.,-2.],'f4'))
    p,t = np.arange(4), np.array([5,4])
    config = {'hidden':12,'lr':.002,'weight_decay':.01,'epochs':1,'microbatch':2,'batch':4,'time_unit':365.,'pair_weight':.25}
    args = (study,p,t,e.Scale.fit(x[p]),[0.,1.,5.],2,1,config,17,tmp_path/'state.pt','fixture',torch.device('cpu'),False)
    hist = e.Scale.fit(study['seq_values'][:4])
    rates,binp,lab = go.fit_predict(*args,history_scaler=hist)
    repeat = go.fit_predict(*args,history_scaler=hist)
    assert rates.shape == (2,2,2) and binp.shape == (2,1) and lab.shape == (2,1,3)
    assert (rates>0).all() and ((binp>0)&(binp<1)).all() and (np.diff(lab,axis=-1)>0).all()
    np.testing.assert_array_equal(np.asarray(repeat[1]),binp)
    reverse = go.fit_predict(study,p,t[::-1],*args[3:],history_scaler=hist)
    np.testing.assert_allclose(reverse[1],binp[::-1],atol=1e-7)


def test_torch_cpu_real_autograd_and_update_resume():
    if importlib.util.find_spec('torch') is None:
        if __import__('os').environ.get('V6_REQUIRE_TORCH') == '1':
            pytest.fail('PyTorch required by this test invocation')
        pytest.skip('run separately on the specified PyTorch interpreter')
    proof = module('torch_engine').parity('cpu')
    assert proof['forward_max_abs'] <= 1e-6
    assert proof['grad_max_abs'] <= 1e-6
    assert proof['microbatch_max_abs'] <= 1e-6
    assert proof['resume_max_abs'] == 0.
