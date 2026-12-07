import numpy as np
import pandas as pd
import pytest
import public_sources as ps


def source():
    md=pd.DataFrame({'Sample ID':['z','a','p','q','b','c'], 'PatientID':['A','A','A','B','B','C'],
                     'Cohort':['Cohort1']*6, 'Sample_type':['Gut']*6,
                     'Group':['Post_1M-','Post_1-3M','Pre','Post_1M-','Post_1-3M','Pre'],
                     'NominalDay':[3,30,None,7,30,'unresolved']})
    raw=b'species\tc\tb\ta\tp\tq\tz\nx\t1\t0\t0\t1\t1\t4\ny\t0\t0\t3\t0\t1\t0\n'
    return md,raw


def test_exact_join_before_closure_and_longitudinal_filter():
    m,b=source(); p,who,t,stage,a=ps.join_microbiome(m,b,'Gut')
    assert list(who)==['A','A'] and list(t)==[3,30]
    np.testing.assert_allclose(p,[[1,0],[0,1]])
    assert list(stage)==['Post_1M-','Post_1-3M']
    assert a['zero_mass_specimens']==1 and a['without_numeric_day']==2
    assert a['eligible_people']==1 and a['header_matches']==6


@pytest.mark.parametrize('problem', ['missing_sample','duplicate_header','duplicate_metadata_id','same_day','negative','nonfinite'])
def test_join_fails_closed_on_ambiguous_or_invalid_profiles(problem):
    md,raw=source()
    if problem=='missing_sample':raw=raw.replace(b'\tb\ta',b'\tX\ta')
    if problem=='duplicate_header':raw=raw.replace(b'\tb\ta',b'\ta\ta')
    if problem=='duplicate_metadata_id':md.loc[0,'Sample ID']='a'
    if problem=='same_day':md.loc[1,'NominalDay']=3
    if problem=='negative':raw=raw.replace(b'\t4\n',b'\t-1\n')
    if problem=='nonfinite':raw=raw.replace(b'\t4\n',b'\tnan\n')
    with pytest.raises(ValueError): ps.join_microbiome(md,raw,'Gut')
