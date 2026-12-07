"""Analytic unit fixtures, not synthetic patients for any clinical experiment."""
import math
import itertools
import numpy as np
import pytest


def test_clock_cocycle_zero_gap_and_continuity():
    from v3_math import fraction
    for theta,k,t0 in itertools.product((0.,.1),(0.,.7,3.),(.5,5.)):
        f=lambda a,b:fraction(a,b,theta,k,t0)
        assert f(2,2)==0
        assert (1-f(1,3))*(1-f(3,8))==pytest.approx(1-f(1,8),abs=4e-16)
        assert abs(f(1,4+1e-9)-f(1,4-1e-9))<3e-9
    with pytest.raises(ValueError):fraction(5,4,.1,1,1)


def test_alpha_conventions_arc_speed_and_fixed_anchor_flow():
    from v3_math import power_path,arc, fraction
    p=np.array([1.,0.,0.]);a=np.array([.01,.79,.20]);u=.23
    angle=np.arccos(np.sqrt(p)@np.sqrt(a));w=np.sin(u*angle)/(np.sin((1-u)*angle)+np.sin(u*angle))
    np.testing.assert_allclose(power_path(p,a,w,.5),arc(p,a,u),atol=1e-14)
    assert not np.allclose(power_path(p,a,u,.5),arc(p,a,u))
    np.testing.assert_allclose(power_path(p,a,u,1.),(1-u)*p+u*a)
    x=np.array([.2,.3,.5]);z=x**(1-u)*a**u;np.testing.assert_allclose(power_path(x,a,u,0),z/z.sum())
    f=lambda i,j:fraction(i,j,.02,.7,1.)
    np.testing.assert_allclose(arc(arc(p,a,f(1,3)),a,f(3,7)),arc(p,a,f(1,7)),atol=1e-14)


def test_fast_grid_losses_match_direct_on_faces_ties_and_identical_anchor():
    from semigroup_v3 import grid_losses
    from v3_math import arc
    rng=np.random.default_rng(21);f=np.array([.0,.01,.01,.34,.5,.95,.99999,1.]);p=np.array([0.,.13,.17,.70]);y=rng.dirichlet(np.ones(4))
    for a in [p,p[::-1],np.array([1.,0.,0.,0.])]:
        tv,h2=grid_losses(np.sqrt(p),np.sqrt(a),np.sqrt(y),f)
        preds=np.array([arc(p,a,v) for v in f]);np.testing.assert_allclose(tv,abs(preds-y).sum(1)/2,atol=3e-13);np.testing.assert_allclose(h2,1-np.sqrt(preds)@np.sqrt(y),atol=3e-13)


def test_inner_clock_training_matches_bruteforce_double_exclusion():
    from semigroup_v3 import train_selector,GRID
    from v3_math import arc,fraction
    rng=np.random.default_rng(25);p=rng.dirichlet([1.,.3,2.],size=12);who=np.repeat(np.arange(4),3);day=np.tile([1.,2.,9.],4)
    sel,loss=train_selector(p,who,day)
    expected=np.zeros((len(GRID),2))
    for g in set(who):
        for i,j in itertools.combinations(np.flatnonzero(who==g),2):
            root=np.sqrt(p[(who!=g)&(day==day[j])]).sum(0);a=(root/np.linalg.norm(root))**2
            for n,(th,k,t0) in enumerate(GRID):
                v=arc(p[i],a,fraction(day[i],day[j],th,k,t0));expected[n]+=[abs(v-p[j]).sum()/24,(1-np.sqrt(v)@np.sqrt(p[j]))/12]
    np.testing.assert_allclose(loss,expected,atol=2e-13)
    assert sel['TV']['index']==np.argmin(expected[:,0]) and sel['H2']['index']==np.argmin(expected[:,1])


def test_conformal_order_statistic_by_exact_exchangeable_ranks():
    from v3_math import conformal_radius
    for n in (3,9,14,19):
        all_scores=np.arange(n+1,dtype=float);inside=[]
        for i in range(n+1):inside.append(all_scores[i]<=conformal_radius(np.delete(all_scores,i),.1))
        assert sum(inside)==math.ceil((n+1)*.9)
    assert np.isinf(conformal_radius([1.,3.],.1))
    with pytest.raises(ValueError):conformal_radius([float('nan')],.1)


def test_coalition_efficiency_dummy_and_block_reordering():
    from coalition_v3 import coalition_game,allocate
    x=np.array([[2.,3.,4.,8.],[-1.,5.,2.,9.]]);bg=np.array([[0.,2.,1.,1.],[1.,1.,3.,0.]])
    def pred(a):return a[:,0]*a[:,1]*a[:,2]+a[:,1]
    lab=np.array([0,0,1,2]);v=coalition_game(pred,x,bg,lab);phi=allocate(v)
    np.testing.assert_allclose(v[0]+phi.sum(1),pred(x),atol=1e-12);np.testing.assert_allclose(phi[:,2],0,atol=1e-12)
    # The entire first block comes from a single background draw, never independently resampled coordinates.
    np.testing.assert_allclose(v[2],np.mean(bg[:,0]*bg[:,1])*x[:,2]+bg[:,1].mean())
    order=[1,0,2,3];z=coalition_game(lambda a:pred(a[:,order]),x[:,order],bg[:,order],lab[order]);np.testing.assert_allclose(v,z)


def test_shuffled_quotient_is_new_joint_mask_game_not_relabelled_phi():
    from coalition_v3 import coalition_game,atomic_values,allocate
    rng=np.random.default_rng(29);x=rng.normal(size=(5,4));bg=rng.normal(size=(6,4));p=lambda a:a[:,0]*a[:,1]*a[:,2]+a[:,3]
    full=coalition_game(p,x,bg,np.arange(4));individual=allocate(full)
    for labels in [np.array([1,0,1,2]),np.array([0,1,1,2])]:
        direct=coalition_game(p,x,bg,labels);np.testing.assert_allclose(atomic_values(full,labels),direct,atol=1e-14)
        assert not np.allclose(allocate(direct)[:,1],individual[:,labels==1].sum(1))


def test_model_consistent_shapley_oscillation_bound():
    from coalition_v3 import allocate,ambiguity_certificate
    # Two functions agree at baseline and full input, disagree on partial information.
    games=np.array([[[0.],[1.],[0.],[1.]],[[0.],[0.],[1.],[1.]]]);attained=np.ptp([allocate(v) for v in games],axis=0)
    cap=ambiguity_certificate(games);np.testing.assert_allclose(attained,[[1.,1.]]);np.testing.assert_allclose(cap,attained)
    shifted=games+np.array([0.,.4])[:,None,None];np.testing.assert_allclose(np.ptp([allocate(v) for v in shifted],axis=0),attained)
    assert (ambiguity_certificate(shifted)>=attained-1e-13).all()


def test_coupled_hazard_monotonicity_interval_boundaries():
    from survival_v3 import cumulative_risk,period_data
    h=np.array([[0.,.9,1.],[.12,0.,.3]]);f=cumulative_risk(h);np.testing.assert_allclose(f,[[0.,.9,1.],[.12,.12,.384]])
    assert ((np.diff(f,axis=1)>=0).all() and (f>=0).all() and (f<=1).all())
    with pytest.raises(ValueError):cumulative_risk([[.1,1.01,0]])
    x=np.arange(6.)[:,None];t=np.array([24.,25.,35.,48.,52.,61.]);c=np.array([1,0,1,1,0,0]);a,y,w=period_data(x,t,c)
    # Event at 24 is in bin one, at 48 in bin two, never contributes later rows.
    np.testing.assert_array_equal(a[a[:,0]==0,1:],[[1.,0.,0.]])
    assert y[a[:,0]==3].tolist()==[0,1] and w[a[:,0]==1][-1]==0


def test_identification_figure_renders_interval_collection_in_memory():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from v3_plots import draw
    fig=draw('thoracic_conformal_manski',{'identification':{'budgets':{'1.0':{'lower':.1,'upper':.3}},'ipcw_test_estimate':.15}})
    np.testing.assert_allclose(fig.axes[0].collections[0].get_segments()[0],[[.1,0],[.3,0]]);plt.close(fig)


def test_empirical_ht_is_not_imposed_as_an_identification_constraint():
    from clinical_v3 import completion_band,remaining_cif
    from calibration import ipcw
    # Reference risk set: one of two records is censored before the horizon. Fully observed test labels have width zero.
    t=np.array([8.,12.]);c=np.array([1,0]);y,w=ipcw(t,c,10,[3.,12.],[0,0]);lo,hi=completion_band(y==1,np.zeros(2,bool),np.zeros(2,bool),np.zeros(2),1.)
    assert lo.mean()==hi.mean()==.5 and np.mean(w*y)>hi.mean()
    # One failure at 2, one death at 4, two followed beyond 6. Conditional risk after day 2 is zero.
    np.testing.assert_allclose(remaining_cif([2,4,8,9],[1,2,0,0],[1,2,5],6),[.25,0,0])


def test_manski_completion_band_and_censor_budget():
    from clinical_v3 import completion_band
    fail=np.array([1,0,0,0,0],bool);tie=np.array([0,1,0,0,0],bool);cen=np.array([0,0,1,1,0],bool);q=np.array([0.,0.,.2,.7,0.]);mar=(1+.2+.7)/5
    last=(1.,0.)
    for eps in (0.,.05,.10,1.):
        lo,hi=completion_band(fail,tie,cen,q,eps);assert lo.mean()<=mar+1e-15 and mar<=hi.mean();assert lo.mean()<=last[0]+1e-15 and hi.mean()>=last[1]-1e-15;last=lo.mean(),hi.mean()
    assert last==pytest.approx((.2,.8))
    with pytest.raises(ValueError):completion_band(fail,fail,cen,q,1.)
