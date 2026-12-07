import io,zipfile
import numpy as np
import pytest
from public_sources import xlsx_tables
from polytope_xai import Polytope
from riemannian_ou import inner_theta,edges


def test_xlsx_formatting_only_rows_do_not_become_headers():
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w') as z:
        z.writestr('xl/worksheets/sheet1.xml','<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"/><row r="2"><c r="B2" t="inlineStr"><is><t>stage</t></is></c></row><row r="3"><c r="B3"><v>4</v></c></row></sheetData></worksheet>')
    _,h,v=xlsx_tables(b.getvalue())[0];assert h==['','stage'] and v==[[None,'4']]


def test_strict_tree_branch_cannot_be_reached_at_equality():
    # Tree computation unit fixture, not a fitted clinical model.
    class Struct:
        children_left=np.array([1,-1,-1]);children_right=np.array([2,-1,-1]);feature=np.array([0,-2,-2]);threshold=np.array([.5,-2,-2]);value=np.array([[[.5,.5]],[[.9,.1]],[[.1,.9]]])
    class Tree:tree_=Struct();classes_=np.array([0,1])
    p=Polytope([[1]],[.5],0,[(0,1)])
    assert hasattr(p,'tree_risk'),'tree risk LP leaf solver missing'
    np.testing.assert_allclose(p.tree_risk(Tree()),[.1,.1]);np.testing.assert_allclose(Polytope([[1]],[.5],.2,[(0,1)]).tree_risk(Tree()),[.1,.9])


def test_nested_theta_unaffected_by_outer_person_data():
    # Unit sphere and grouping identities; no clinical outcomes simulated.
    group=np.repeat(np.arange(4),3);time=np.tile([1,2,3],4);a=np.linspace(.1,1.2,12);root=np.c_[np.cos(a),np.sin(a)];pairs,_=edges(group,time);grid=np.array([0,.2,1.]);t1,l1=inner_theta(root,group,time,pairs,1,grid);root[group==1]=[1.,0.];t2,l2=inner_theta(root,group,time,pairs,1,grid);assert t1==t2;np.testing.assert_allclose(l1,l2,rtol=0,atol=1e-14)


def test_nested_sufficient_statistics_equal_explicit_two_person_exclusion():
    g=np.repeat(np.arange(4),3);t=np.tile([1,2,4],4);v=np.array([.1,.5,.2,.9,1.1,.3,1,.6,.4,.3,.7,.8]);r=np.c_[np.cos(v),np.sin(v)];pairs,_=edges(g,t);grid=np.array([0,.2,.9]);from riemannian_ou import relax
    _,fast=inner_theta(r,g,t,pairs,0,grid);expected=[]
    for theta in grid:
        per=[]
        for person in [1,2,3]:
            zs=[]
            for i,j in pairs[g[pairs[:,0]]==person]:
                a=r[(g!=0)&(g!=person)&(t==t[j])].sum(0);a/=np.linalg.norm(a);pred=relax(r[i]**2,a**2,t[j]-t[i],theta);zs.append(1-np.sqrt(pred)@r[j])
            per.append(np.mean(zs))
        expected.append(np.mean(per))
    np.testing.assert_allclose(fast,expected,rtol=0,atol=1e-13)


def test_observed_gap_holds_out_all_query_date_fields():
    import pandas as pd
    from landmark_builder import observed_gap_stress
    v=pd.DataFrame({'key':['a']*4,'pt':['one']*4,'form':list('abcd'),'status_day':[0.,200.,400.,600.],'avail':[1.,201.,401.,601.],'lag':[1.]*4,'creat':[1.,3.,2.,8.],'bmi':[25.,24.,23.,22.],'ef':[45.]*4,'fev':[2.]*4,'dial':[0.]*4,'fail_day':[np.nan]*4,'retx_day':[np.nan]*4,'PX_STAT':['A']*4})
    a=observed_gap_stress(v);v.loc[3,['creat','bmi']]=[15.,44.];b=observed_gap_stress(v);np.testing.assert_equal(a[['bmi','creat','slope','planned_h']].values,b[['bmi','creat','slope','planned_h']].values);assert a.target.iloc[0]==8 and b.target.iloc[0]==15
