"""Analytic operators and boundary fixtures. No simulated records are used for clinical evidence."""
import itertools


def test_rna_adapter_accepts_superset_without_positional_matching():
    import geo_full_v4 as reader
    assert hasattr(reader, 'reference_axis') and hasattr(reader, 'aligned_values')
    axes = [pd.Index(['extra', 'b', 'a']), pd.Index(['a', 'b'])]
    required = reader.reference_axis(iter(axes), 2)
    frame = pd.DataFrame({'value': [90., 20., 10.]}, index=axes[0])
    np.testing.assert_array_equal(reader.aligned_values(frame, required), [10., 20.])


def test_rna_adapter_refuses_missing_required_or_duplicate_ids():
    import geo_full_v4 as reader
    assert hasattr(reader, 'aligned_values')
    required = pd.Index(['a', 'b'])
    for index in (['a', 'extra'], ['a', 'b', 'a']):
        frame = pd.DataFrame({'value': np.ones(len(index))}, index=index)
        with pytest.raises(ValueError):reader.aligned_values(frame, required)


def test_bootstrap_ipcw_brier_is_not_self_normalized():
    from metrics_v4 import scored
    import numpy as np
    # Squared errors .25 and .25; one censor-adjusted weight is two.
    z=scored([.5,.5],[0,1],[1,2],[1,1]);assert z['brier']==pytest.approx(.375);assert z['auc']==.5


def test_weighted_auc_ties_and_zero_weight():
    from metrics_v4 import scored
    z=scored([.8,.8,.9,.99],[0,1,1,0],[1,1,1,0],[1,1,1,1]);assert z['auc']==pytest.approx(.75)


def test_transfer_temperature_keeps_zero_logit_fixed():
    from transport_v4 import temperature
    f=temperature([.1,.2,.6,.9],[0,1,0,1],[1,1,1,1]);assert f([.5])[0]==pytest.approx(.5)


def test_observed_types_count_terminal_ties_as_unknown():
    from renal_esrd_v4 import observed_types
    import pandas as pd
    d=pd.DataFrame({'time':[1,1,2,4],'event':[1,2,0,2],'renal_tie':[False,True,False,False]});assert observed_types(d,3).tolist()==[0,2,3,1]


def test_survival_unknown_after_early_censor_cannot_be_known_failure():
    from conformal_survival_v4 import coverage_flags
    a,b=coverage_flags([2,2],[0,1],[4,4],6,False);assert a.tolist()==[False,False] and b.tolist()==[True,False]


def test_nullspace_vector_has_full_ridge_certificate():
    from rashomon_spectral_v4 import Fisher
    import numpy as np
    f=Fisher(np.array([[1.,0.,0.],[-1.,0.,0.]]),np.array([.25,.75]),.5);assert f.width([0.,0.,1.],.25)==pytest.approx(2.)

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog


@pytest.mark.parametrize('seed,d,n',[(1,3,2),(2,4,3),(3,7,4),(4,5,6),(5,9,7)])
def test_tv_median_matches_independent_epigraph_lp(seed,d,n):
    from simplex_duality_v4 import tv_median
    p=np.random.default_rng(seed).dirichlet(np.full(d,.25),n);q=tv_median(p);I=np.tile(np.eye(d),(n,1));neg=-np.eye(n*d);v=p.ravel()
    lp=linprog(np.r_[np.zeros(d),np.ones(n*d)],A_ub=np.r_[np.c_[I,neg],np.c_[-I,neg]],b_ub=np.r_[v,-v],A_eq=[np.r_[np.ones(d),np.zeros(n*d)]],b_eq=[1],bounds=(0,None),method='highs');assert lp.success
    assert q.sum()==pytest.approx(1) and q.min()>=0;assert abs(p-q).sum()==pytest.approx(lp.fun,abs=1e-9)
    lo=(p<q-1e-10).sum(0)*2-n;hi=n-2*(p>q+1e-10).sum(0);assert np.max(lo[q>1e-10])<=np.min(hi)


def test_median_permutations_and_zero_coordinate():
    from simplex_duality_v4 import tv_median
    p=np.array([[1.,0,0,0],[0,1.,0,0],[0,0,1.,0]]);np.testing.assert_allclose(tv_median(p[::-1,::-1])[::-1],tv_median(p));assert tv_median(p)[3]==0


def test_loo_median_excludes_inner_profile():
    from simplex_duality_v4 import median_without,tv_median
    p=np.random.default_rng(7).dirichlet(np.ones(8),5);s=np.sort(p,axis=0)
    for i in range(len(p)):np.testing.assert_allclose(median_without(s,p[i]),tv_median(np.delete(p,i,axis=0)))


@pytest.mark.parametrize('f',[0.,.2,.5,.8,1.])
def test_huber_closed_segment_mass_and_reversal(f):
    from simplex_duality_v4 import huber_path
    p=np.array([.7,0,.3]);q=np.array([0,.8,.2]);v=huber_path(p,q,f,.05);np.testing.assert_allclose(v,huber_path(q,p,1-f,.05));assert v.sum()==pytest.approx(1) and min(v)>=0
    if f in (0,1):np.testing.assert_allclose(v,q if f else p)


def test_scale_features_use_origin_only_and_have_ordered_gap():
    from simplex_duality_v4 import scale_inputs
    p=np.array([[1.,0.],[.5,.5]]);v=scale_inputs(p,p,np.array([1.,7.]));np.testing.assert_allclose(v[:,0],0);assert v[0,1]<v[1,1] and v[0,2]<v[1,2]


@pytest.mark.parametrize('seed,d,n',[(11,9,5),(12,4,12),(13,20,4),(14,7,7)])
def test_hessian_witness_and_masked_dual_norm(seed,d,n):
    from rashomon_spectral_v4 import Fisher
    r=np.random.default_rng(seed);x=r.normal(size=(n,d));p=r.uniform(.1,.9,n);f=Fisher(x,p,.07);H=(x.T*(p*(1-p)))@x/n+.07*np.eye(d);v=r.normal(size=d);v[1::2]=0;eps=.014
    b=f.witness(v,eps);np.testing.assert_allclose(f.apply_inv(v),np.linalg.solve(H,v),atol=1e-10);assert .5*b@H@b==pytest.approx(eps,abs=1e-10);assert 2*v@b==pytest.approx(f.width(v,eps),abs=1e-10)


def test_curvature_law_for_normalized_eigencontrast():
    from rashomon_spectral_v4 import Fisher
    x=np.diag([3.,2.,1.]);p=np.full(3,.5);f=Fisher(x,p,.1);assert f.width([1,0,0],.01)/f.width([0,0,1],.01)==pytest.approx(np.sqrt((.1+1/12)/(.1+9/12)))


def test_finite_candidates_need_not_attain_ellipsoid_extreme():
    from rashomon_spectral_v4 import Fisher
    f=Fisher(np.eye(2),np.array([.5,.5]),1);assert f.width([1,0],.01)>np.ptp([0.,.001]);assert f.width([0,0],.01)==0


def test_screen_fitted_on_training_labels_only():
    from rashomon_spectral_v4 import Screen
    x=np.array([[0,1,2],[1,0,1],[2,0,1],[3,1,2]],float);y=np.array([0,0,1,1]);s=Screen(x,y,1);assert s.ids.tolist()==[0];s.transform(np.full((2,3),1e7));assert s.mean[0]==pytest.approx(1.5)


def test_corr_components_use_absolute_training_correlations():
    from rashomon_spectral_v4 import corr_groups
    x=np.c_[np.arange(4),-np.arange(4),[1,-1,-1,1]];g=corr_groups(x,.55);assert g[0]==g[1]!=g[2]


@pytest.mark.parametrize('eps',[1.,2.,5.,float('inf')])
def test_gamma_bands_include_reference(eps):
    from renal_esrd_v4 import gamma_band
    a=np.array([[.1,.65,.05,.2],[.3,.5,0,.2]]);l,u=gamma_band(a,eps);mar=a[:,0]+a[:,3]*a[:,0]/(a[:,0]+a[:,1]);assert np.all(l<=mar+1e-14) and np.all(u>=mar-1e-14)
    if np.isinf(eps):np.testing.assert_allclose(l,a[:,0]);np.testing.assert_allclose(u,1-a[:,1])


def test_invalid_gamma_rejected():
    from renal_esrd_v4 import gamma_band
    with pytest.raises(ValueError):gamma_band([[.2,.3,.1,.4]],.5)


def test_competing_interval_mass_and_monotone():
    from hazard_v4 import integrate
    h=np.array([[[.7,.1,.2],[.6,.3,.1],[.5,.2,.3]]]);f,d,s=integrate(h);np.testing.assert_allclose(f,[ [.1,.31,.394] ]);np.testing.assert_allclose(f+d+s,1);assert (np.diff(f)>=0).all()


def test_noncurrent_fields_not_available_at_landmark():
    from renal_data_v4 import classify_forms
    s=np.full(5,10.);day=np.array([9,9,10,11,18.]);avail=np.array([9,12,10,12,19]);end=np.full(5,17.);yes=np.ones(5,bool);p,f=classify_forms(day,avail,s,end,yes);assert p.tolist()==[True,False,True,False,False];assert f.tolist()==[False,False,False,True,False]


def test_missing_validation_not_a_renal_event():
    from renal_data_v4 import classify_forms
    pre,post=classify_forms(np.array([15.]),np.array([np.nan]),np.array([10.]),np.array([30.]),np.array([True]));assert not pre.any() and not post.any()


def test_competing_tie_not_primary_failure():
    from renal_data_v4 import adjudicate
    t,c,tie=adjudicate(np.array([0.,0.,0.]),np.array([20.,20.,20.]),np.array([2,0,1]),np.array([20.,20.,18.]));np.testing.assert_array_equal(c,[2,1,1]);np.testing.assert_array_equal(t,[20,20,18]);np.testing.assert_array_equal(tie,[True,False,False])


def test_proxy_is_not_imputed_organ():
    from renal_data_v4 import phenotype
    assert phenotype([1,np.nan,1,np.nan],[np.nan,2,2,np.nan]).tolist()==['EF_only','FEV_only','both','neither']


def test_known_negative_requires_both_flags():
    from renal_data_v4 import flag_state
    y,neg=flag_state(np.array(['Y','N','','N']),np.array(['','N','Y','']));assert y.tolist()==[True,False,True,False] and neg.tolist()==[False,True,False,False]


def test_design_unknown_category_never_updates_vocabulary():
    from hazard_v4 import Design
    a=pd.DataFrame({'x':[1.,np.nan,3.],'cat':['a','b','b']});d=Design(a,['x'],['cat']);v=d.transform(pd.DataFrame({'x':[900.],'cat':['alien']}));assert 'alien' not in d.categories['cat'] and np.isfinite(v).all() and d.median[0]==2


def test_shared_source_target_people_removed():
    from renal_esrd_v4 import source_only
    assert source_only(np.array([1,2,2,3]),np.array([2,4])).tolist()==[True,False,False,True]


def test_cqr_nonnegative_correction_and_no_crossing():
    from lab_v4 import cqr_bounds
    lo,hi=cqr_bounds(np.array([3.,-.3]),np.array([2.,1.]),-.2);np.testing.assert_allclose(lo,[2,0]);np.testing.assert_allclose(hi,[3,1])


def test_asymmetric_patient_max_not_visit_quantile():
    from lab_v4 import tails
    y=np.r_[0.,np.full(10,2.)];mu=np.ones(11);cl=np.r_[0,0,np.arange(1,10)];a,b=tails(y,mu,np.ones(11),cl,.1,.1);assert a==1 and b==1


@pytest.mark.parametrize('alpha',[.1,.2,.5])
def test_weighted_quantile_with_test_atom_agrees_with_rank(alpha):
    from bounds_v4 import WeightedRank
    from v3_math import conformal_radius
    x=np.arange(15.);q=WeightedRank(x,np.ones(15)).get(alpha,1.);assert q==pytest.approx(conformal_radius(x,alpha))


def test_infinite_weight_atom_gives_trivial_bound():
    from bounds_v4 import WeightedRank
    assert np.isinf(WeightedRank([.1,.3],[1,2]).get(.2,50))


def test_quantile_first_crossing_not_future_decrease():
    from conformal_survival_v4 import grid_quantile
    v=grid_quantile(np.array([[.2,.1,.4],[0,0,.05]]),[10,20,30],.1);np.testing.assert_allclose(v,[5,30])


def test_completion_coverage_limits():
    from conformal_survival_v4 import coverage_flags
    lo,hi=coverage_flags([2,7,9,3],[0,0,1,2],[5,5,5,5],10,True);assert lo.tolist()==[False,True,True,True] and hi.all()


def test_safeguard_no_larger_than_conservative():
    from conformal_survival_v4 import safeguard
    np.testing.assert_array_equal(safeguard([2,9],[3,5]),[2,5])


def test_perturbation_excludes_immutable_features():
    from conformal_survival_v4 import perturb
    x=np.array([[12.,30.],[14.,18.]]);v=perturb(x,['AgeBaseline','BMIBaseline'],'BMIBaseline',17.);np.testing.assert_array_equal(v[:,0],x[:,0]);np.testing.assert_array_equal(v[:,1],[28,17]);
    with pytest.raises(ValueError):perturb(x,['AgeBaseline','BMIBaseline'],'AgeBaseline',1)


def test_manuscript_lexical_audit_rejects_changed_tex_point():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'06_Experiments/Unified'))
    from v4_publication import audit_numeric_rows
    docs={'md':'| Method | CI |\n|---|---|\n| Ridge | 0.60 [0.51, 0.69] |','tex':r'Ridge & \shortstack[l]{0.61\\{[0.51, 0.69]}} \\'}
    with pytest.raises(ValueError,match='LaTeX'):audit_numeric_rows([['Ridge','0.60 [0.51, 0.69]']],{'0.60','0.51','0.69'},docs)


def test_additive_cli_exposes_v4_without_running_a_fit():
    import subprocess,sys
    from pathlib import Path
    script=Path(__file__).resolve().parents[1]/'06_Experiments/Unified/run.py'
    p=subprocess.run([sys.executable,'-I','-B',str(script),'--help'],capture_output=True,text=True,check=True)
    assert '--v4' in p.stdout and all(k in p.stdout for k in ['thoracic_conformal_manski','renal_esrd_v4','simplex_duality_v4','rashomon_spectral_v4','conformal_survival_v4'])


def test_plot_intervals_allow_point_outside_percentile_interval():
    import matplotlib.pyplot as plt
    from figures_v4 import intervals
    fig,ax=plt.subplots();intervals(ax,[('method',{'estimate':.6,'ci95':[.2,.5]})],'score');assert len(ax.collections)>0 and ax.get_xlabel()=='score';plt.close(fig)


def test_conservative_time_lower_bound_rank_enumeration():
    from bounds_v4 import WeightedRank
    # Five exchangeable positions; event times dominate the observed follow-up proxy.
    score=np.array([-2.,-1.,0.,1.,2.]);hit=[]
    for i in range(5):
        q=WeightedRank(np.delete(score,i),np.ones(4)).get(.2,1.);hit.append(score[i]<=q)
    assert sum(hit)==4


def test_group_conditioning_survives_missing_competing_class():
    from hazard_v4 import Model
    d=pd.DataFrame({'x':np.linspace(-1.,1.,24),'time':np.tile([1,2,3,5,6,7],4),'event':np.tile([1,0,1,0,1,0],4)})
    m=Model(d,['x'],[],[2,4,6],.1,'coupled');p=m.predict(d);assert p.shape==(24,3) and np.all(np.diff(p,axis=1)>=0) and np.all((p>=0)&(p<=1))


def test_unseen_domain_has_no_informative_weighted_set_guarantee():
    from bounds_v4 import WeightedRank,binary_scores
    p=np.array([.1,.9]);s=binary_scores(p,[0,1],[False,False]);np.testing.assert_allclose(s,[.9,.9]);assert np.isinf(WeightedRank(s,[1,1]).get(.1,10))


def test_seeded_patient_split_reproducible_and_disjoint():
    from hazard_v4 import folds
    g=np.repeat(np.arange(20),2);a=list(folds(g,5,27181));b=list(folds(g,5,27181));assert sorted(np.concatenate([t for _,t in a]))==list(range(40))
    for (s,t),(u,v) in zip(a,b):np.testing.assert_equal(t,v);assert not set(g[s])&set(g[t])
