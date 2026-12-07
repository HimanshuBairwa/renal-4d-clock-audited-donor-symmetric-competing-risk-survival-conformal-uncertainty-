import importlib.util
import numpy as np
import pytest
from calibration import fit_calibrator,ipcw
from polytope_xai import Polytope


def test_aj_same_day_death_not_failure():
    assert importlib.util.find_spec('thoracic_sensitivity') is not None,'no competing-risk sensitivity engine'
    from thoracic_sensitivity import aj
    np.testing.assert_allclose(aj([1,1,2,3],[1,2,0,1],2),[.25,.25,.5]);np.testing.assert_allclose(aj([1,1,2,3],[1,2,0,1],3),[.75,.25,0])


def test_ipcw_zero_support_rejected_and_horizon_censor_known():
    with pytest.raises(ValueError):ipcw([2],[0],2,[1],[0])
    y,w=ipcw([2],[0],2,[2,3],[0,1]);assert y[0]==0 and w[0]==1


def test_platt_uses_only_positive_weight_development_labels():
    p=np.array([.02,.1,.3,.5,.85,.99]);y=np.array([0,0,1,0,1,1]);w=np.array([1,1,1,0,1,1]);a=fit_calibrator(p,y,w,'platt');y[3]=1;b=fit_calibrator(p,y,w,'platt');np.testing.assert_allclose(a(p),b(p),rtol=0,atol=1e-12)


def test_next_assay_refines_not_enlarges():
    p=Polytope([[1,1]],[1],0,[(0,1)]*2);b=p.linear([1,-1]);c=p.observe([1,.1],.55,.05).linear([1,-1]);assert b[0]<c[0]<c[1]<b[1];np.testing.assert_allclose(p.observe([1,1],1,.01).linear([1,-1]),b)
