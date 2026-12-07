import inspect
import numpy as np
from riemannian_ou import inner_theta,edges


def test_inner_mean_reversion_can_use_memory_without_leaking_outer():
    assert 'source_roots' in inspect.signature(inner_theta).parameters,'memory anchoring not implemented'
    g=np.repeat(np.arange(4),3);t=np.tile([1,2,6],4);a=np.linspace(.1,1.2,len(g));r=np.c_[np.cos(a),np.sin(a)];ed,_=edges(g,t);src=r.copy();src[1::3]=src[::3];_,val=inner_theta(r,g,t,ed,0,np.array([0.,.2]),source_roots=src)
    vv=[]
    for h in [1,2,3]:
        er=[1-src[i]@r[j] for i,j in ed if g[i]==h];vv.append(np.mean(er))
    np.testing.assert_allclose(val[0],np.mean(vv),atol=1e-13)


def test_alternative_week_index_does_not_double_count_phase():
    import riemannian_ou as m
    assert hasattr(m,'week_index');assert m.week_index('2W_3M')==11 and m.week_index('2W_6M')==11
    assert m.week_index('1D_3M') is None
