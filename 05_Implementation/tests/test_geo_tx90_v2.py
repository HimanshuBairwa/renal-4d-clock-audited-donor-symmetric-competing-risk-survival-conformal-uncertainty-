import numpy as np
import pytest
import public_benchmarks as pb
import thoracic_sensitivity as ts


def test_signed_group_sum_can_cancel_without_loss_of_magnitude():
    phi=np.array([[3.,-3.,1.],[-2.,2.,-1.]])
    lab=np.array(['a','a','b'])
    np.testing.assert_allclose(pb.group_importance(phi,lab,'abs_signed_sum'),[0.,1.])
    np.testing.assert_allclose(pb.group_importance(phi,lab,'total_magnitude'),[5.,1.])
    # Permuting feature labels must not permute the reporting order of groups.
    np.testing.assert_allclose(pb.group_importance(phi,lab[::-1],'total_magnitude'),[3.5,2.5])


def test_scaler_fit_only_on_training_data_and_no_missing_oof():
    rng=np.random.default_rng(4);x=rng.normal(size=(60,3));y=np.tile([0,1],30);groups=np.arange(60)
    folds=list(pb.group_splits(groups,5,22))
    yp=pb.geo_predictions(x,y,folds,seed=22)
    assert set(yp)=={p+'_'+m for p in ['Unscaled','Standard','Robust'] for m in ['ElasticNet','HistGB']}
    assert all(z.shape==(60,) and np.isfinite(z).all() for z in yp.values())
    # Independent direct fit on a fold, evaluated at its untouched holdout.
    from sklearn.preprocessing import RobustScaler
    from sklearn.linear_model import LogisticRegression
    a,b=folds[0]; sc=RobustScaler().fit(x[a]);model=LogisticRegression(solver='saga',l1_ratio=.5,C=.5,max_iter=5000,tol=1e-6,random_state=22).fit(sc.transform(x[a]),y[a]);np.testing.assert_allclose(yp['Robust_ElasticNet'][b],model.predict_proba(sc.transform(x[b]))[:,1])


def test_retransplant_and_report_dates_cannot_identify_transplant_landmark():
    result=ts.tx90_gate({'THORACIC_FOLLOWUP_DATA.csv':['TRR_ID_CODE','RETXDATE','PX_STAT_DATE','VAL_DT_TRF','FOL_CD'],
                         'THORACIC_ADDTL_HLA.csv':['TRR_ID_CODE','RT_DON_RETYP']})
    assert result['status']=='not_estimable_missing_index_transplant_date'
    assert not result['model_fit']
    for field in ['heldout_failures','heldout_tie_rate','HLA_Brier_delta','adequate_power']:
        assert result[field] is None


def test_supplied_index_uses_transplant_plus_90_and_only_available_forms():
    # Pure eligibility arithmetic fixture; no simulated outcomes used in any fitted model.
    import pandas as pd
    from landmark_builder import build
    v=pd.DataFrame({'key':['a']*3,'pt':['one']*3,'form':list('abc'), 'status_day':[12.,70.,510.],
                    'avail':[15.,105.,515.], 'lag':[3.,35.,5.], 'creat':[1.,7.,3.], 'bmi':[20.]*3,
                    'ef':[48.]*3,'fev':[2.]*3,'dial':[0.]*3,'fail_day':[np.nan]*3,'retx_day':[np.nan]*3,
                    'PX_STAT':['A']*3,'GRF_STAT':['Y']*3})
    q,_=build(v,transplant_day=pd.Series([10.],index=['a']))
    assert q.s.item()==100. and q.creat.item()==1. and q.n_forms.item()==1
    q,_=build(v,transplant_day=pd.Series([np.nan],index=['a']))
    assert q.empty


def test_tx90_entry_point_refuses_none_instead_of_using_frozen_landmark():
    with pytest.raises(ValueError, match='verified transplant origin'):
        ts.evaluate_tx90_from_verified_origins(None,None,None,43)


def test_event_free_holdout_still_has_brier_but_no_discrimination():
    z=ts.tx90_heldout_metrics(np.array([.2,.3,.1]),np.zeros(3,int),np.array([1.,2.,0.]))
    assert z['events']==0 and z['n_known']==2 and z['auc_ipcw'] is None and z['citl_offset'] is None
    np.testing.assert_allclose(z['brier_ipcw'],(.2**2+2*.3**2)/3)
    assert ts.tx90_heldout_metrics(np.array([.2]),np.array([0]),np.array([0.]))['brier_ipcw'] is None


def test_measured_zero_events_retained_if_development_cannot_fit():
    # Eligibility/count fixture, not a simulated clinical model fit.
    import pandas as pd
    q=pd.DataFrame({'pt':np.arange(10), 'duration':[400.]*10,'cause':[0]*10,'tie':[False]*10,
                    'end':[400.]*10,'death':[np.nan]*10})
    z=ts.tx90_landmark_comparison(q,{},43)
    assert z['heldout_episodes']==2 and z['heldout_failures']==0 and z['heldout_ties_by365']==0
    assert z['heldout_tie_rate']==0. and z['HLA_Brier_delta'] is None and z['model_fit'] is False


def test_changed_tx_schema_requires_mapping_not_silent_absence_claim():
    with pytest.raises(ValueError,match='mapping'):
        ts.tx90_gate({'THORACIC_FOLLOWUP_DATA.csv':['TRR_ID_CODE','TX_DATE'], 'THORACIC_ADDTL_HLA.csv':['TRR_ID_CODE']})
