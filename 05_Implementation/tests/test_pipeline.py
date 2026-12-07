"""Analytic fixtures only; no model is trained on invented patient outcomes."""
import importlib
import importlib.util
import numpy as np
import pandas as pd
import pytest


def module(name):
    assert importlib.util.find_spec(name) is not None, f'{name} not implemented'
    return importlib.import_module(name)


def test_patient_not_episode_partition():
    g=np.repeat(np.arange(12),3)
    for a,b in module('cohort_audit').group_splits(g,3,23):
        assert set(g[a]).isdisjoint(g[b])


def test_join_rejects_duplicate_typing_rows():
    with pytest.raises(ValueError): module('cohort_audit').join_typing(pd.DataFrame({'key':['a']}),pd.DataFrame({'key':['a','a']}))


def test_hla_is_unordered_and_unknown_is_not_match():
    f=module('cohort_audit').mismatch
    np.testing.assert_equal(f(np.array([[2,3],[1,2],[np.nan,2]]), np.array([[3,2],[2,2],[2,1]])),[0,0,np.nan])


def test_future_report_and_future_measurement_excluded():
    f=module('landmark_builder').as_of
    x=pd.DataFrame({'key':['a']*3,'status_day':[7,8,15], 'avail':[9,14,15], 'x':[4,50,60]})
    r=f(x,pd.Series({'a':10}));assert r.x.tolist()==[4]
    x.loc[1:,'x']=999;assert f(x,pd.Series({'a':10})).x.tolist()==[4]


def test_competing_rates_conserve_probability():
    f=module('competing_risk_cif').integrate_rates
    v=f(np.array([[1.,1.]]),np.array([[2.,2.]]),np.array([.5,.5]))[0]
    np.testing.assert_allclose(v,[(1-np.exp(-3))/3,2*(1-np.exp(-3))/3,np.exp(-3)])
    np.testing.assert_equal(f(np.zeros((1,1)),np.zeros((1,1)),[1]),[[0,0,1]])


def test_partial_exposure_and_no_postevent_time():
    i,k,e,y=module('competing_risk_cif').expand_exposure([45,120],[2,0],[90,365]);np.testing.assert_equal(i,[0,1,1]);np.testing.assert_equal(k,[0,0,1]);np.testing.assert_allclose(e*365,[45,90,30]);np.testing.assert_equal(y,[2,0,0])


def test_early_censor_zero_weight_death_known_negative():
    c=module('calibration');y,w=c.ipcw([50,100,200,500],[0,2,1,0],365,[50,100,200,500],[0,2,1,0]);np.testing.assert_equal(y,[0,0,1,0]);assert w[0]==0 and np.all(w[1:]>0)


def test_future_gap_never_passed_as_forecast_feature():
    f=module('dual_regime_forecaster').forecast_columns();assert not {'target','observed_gap','future_creat','event','follow_end','key','pt'} & set(f);assert 'planned_h' in f


def test_polytope_exact_contrast_and_null_invariant():
    m=module('polytope_xai');p=m.Polytope([[1,1,0,0],[1,1,1,0],[0,0,0,1]],[1,1.4,.2],0,[(0,1)]*4)
    np.testing.assert_allclose(p.linear([1,-1,0,0]),[-1,1]);np.testing.assert_allclose(p.logistic([1,1,0,0],0),[1/(1+np.exp(-1))]*2)
    assert p.observe([1,0,0,0],.8,0).linear([1,-1,0,0])[0]==pytest.approx(.6)


def test_empty_polytope_and_uncertified_risk():
    m=module('polytope_xai');p=m.Polytope([[1,0]],[2],0,[(0,1)]*2)
    with pytest.raises(ValueError):p.linear([1,0])
    q=m.Polytope([[1,1]],[1],0,[(0,1)]*2)
    with pytest.raises(ValueError):q.functional(lambda z:z[0]**2,None,.01,50)


def test_tree_leaf_and_lipschitz_outer_certificate():
    m=module('polytope_xai');p=m.Polytope([[1,1]],[1],0,[(0,1)]*2)
    lo,hi=p.functional(lambda z:z[0]*z[1],2,.025,2000)['outer'];assert lo<=.000001 and hi>=.25-1e-9 and hi<.29


def test_sphere_geodesic_and_theta_zero():
    m=module('riemannian_ou');x=np.array([1.,0.]);y=np.array([0.,1.]);np.testing.assert_allclose(m.geodesic(x,y,.5),[.5,.5],atol=1e-12);np.testing.assert_equal(m.relax(x,y,15.,0.),x)
    np.testing.assert_allclose(m.exp_map(np.sqrt(x),m.log_map(np.sqrt(x),np.sqrt(y))),np.sqrt(y),atol=1e-12)


def test_clr_memory_closed_and_past_only():
    m=module('riemannian_ou');hist=np.array([[1.,0.],[0.,1.]]);a=m.clr_memory(hist,[0.,1.],1.,1.,1e-9);assert np.isfinite(a).all() and a.sum()==pytest.approx(1.)
    with pytest.raises(ValueError):m.clr_memory(hist,[0.,2.],1.,1.,1e-9)


def test_public_rank_agreement_and_additivity():
    m=module('public_benchmarks');r=m.agreement([3,2,1],[1,2,3],1);assert r['tau']==pytest.approx(-1) and r['jaccard']==0
    X=np.array([[0.,0.],[2.,4.]]);phi,base=m.exact_shap(lambda x:x[:,0]+2*x[:,1],np.array([[2.,3.]]),X)
    np.testing.assert_allclose(phi,[[1.,2.]]);assert base[0]+phi.sum()==pytest.approx(8.)
