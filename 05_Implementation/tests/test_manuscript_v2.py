"""Result numbers in publication artifacts are lexical JSON tokens, not re-rounded floats."""
import importlib.util
from pathlib import Path
import pytest


def renderer():
    path=Path(__file__).resolve().parents[2]/'06_Experiments/Unified/manuscript.py'
    assert path.is_file(), 'Missing manuscript generator'
    spec=importlib.util.spec_from_file_location('verified_paper',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


def test_table_values_preserve_exact_json_spelling_and_order_of_ci():
    m=renderer();z=m.decode('{"p":1.23000e-04,"ci":[-9.8000,1.0000]}')
    assert m.estimate(z['p'],z['ci'])=='1.23000e-04 [-9.8000, 1.0000]'


def test_geometry_table_includes_both_population_and_rate_matched_anchor_changes():
    m=renderer();_,_,rows,_=m.tables()['geometry'];part=[r for r in rows if r[0]=='Urine (phase)']
    contrasts=m.artifact('molecular_v2')['clocks']['phase_offset']['benchmarks']['all_ordered']['paired_contrasts']
    for key in ['Pop_Spherical minus Pop_Euclidean','Arith_SphAnchor minus Arith_Euclidean','FR_OU_dual_regime minus Arith_SphAnchor']:
        z=contrasts[key]['TV'];assert any(r[2]==m.estimate(z['mean_delta'],z['ci95']) for r in part),key


def test_table_refuses_unverified_numeric_literal():
    m=renderer()
    with pytest.raises(ValueError, match='numeric token'):
        m.estimate('0.5',[0.1,0.8])
