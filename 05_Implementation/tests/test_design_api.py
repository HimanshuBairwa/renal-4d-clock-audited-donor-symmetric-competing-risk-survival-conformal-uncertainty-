import numpy as np
import pytest
import polytope_xai as m
import public_sources as p


def test_assay_gain_requires_real_prior_and_uses_total_variance():
    assert hasattr(m,'rank_assays'),'need reusable weighted assay optimizer'
    poly=m.Polytope([[1,1]],[1],0,[(0,1)]*2);states=np.array([[0.,1.],[1.,0.]])
    r=m.rank_assays(poly,states,[.25,.75],lambda v:v[:,0],{'unique':[1,0],'duplicate':[1,1]},[1,-1],.1)
    assert r['unique']['expected_brier_gain']==pytest.approx(.1875);assert r['unique']['resolved_fraction']==1
    assert r['duplicate']['expected_brier_gain']==pytest.approx(0);assert r['duplicate']['width_reduction']==pytest.approx(0)
    with pytest.raises(ValueError):m.rank_assays(poly,[[1.,1.]],[1],lambda v:v[:,0],{'x':[1,0]},[1,-1],.1)


def test_assay_schema_matches_exact_tokens_not_column_order():
    assert hasattr(p,'matrix_metadata_audit'),'matrix/header verification absent'
    # Only schema unit fixture, no clinical learner.
    rows=[{'A':'feature','B':'s2','C':'s1'},{'A':'x','B':1.,'C':3.}]
    r=p.matrix_metadata_audit(rows,{'s1','s2'});assert r['matched_header_sample_IDs']==2 and r['numeric_profile_rows']==1 and r['numeric_entries_under_matched_headers']==2
