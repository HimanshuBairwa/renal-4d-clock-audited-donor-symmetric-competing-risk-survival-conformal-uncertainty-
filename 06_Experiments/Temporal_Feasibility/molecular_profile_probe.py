"""Exploratory assay reconstruction. Read-only; anonymous aggregates to stdout.

Data: Yozgat et al., CC BY 4.0, doi:10.6084/m9.figshare.24988658.v1.
See Molecular_Probe_Protocol.md. No clinical labels or model fitting.
Python 3.11.3, numpy 1.26.4, defusedxml 0.7.1. No workbook code is executed.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import io
from itertools import combinations
import json
from pathlib import Path
import platform
import re
import urllib.request
import zipfile

import defusedxml
from defusedxml import ElementTree as ET
import numpy as np

META='https://api.figshare.com/v2/articles/24988658/versions/1'
DOI='10.6084/m9.figshare.24988658.v1'
SIZE=15_263_232
SHA='61fb33da960530160599aa298ac02761e73d99baa72e11805bd11009a74703f1'
NS='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
FIRST_WEEK=re.compile(r'^Patient_(\d+)_(\d+)D_1W$',re.I)
ALL_TAGS=re.compile(r'^Patient_(\d+)_(\d+)([DW])_(\d+)([WM])$',re.I)
MIN_PEOPLE=10
TIE_TOL=1e-12


def retrieve(path):
    if path is None:
        with urllib.request.urlopen(META,timeout=18) as response: meta=json.load(response)
        assert meta['license']['name']=='CC BY 4.0' and meta['is_public'] and not meta['is_embargoed'] and not meta['is_confidential']
        files=[f for f in meta['files'] if f['id']==44012900]
        assert len(files)==1 and files[0]['size']==SIZE and files[0]['name']=='irnf_a_2300736_sm2263.xlsx'
        src=files[0].get('downloadUrl') or files[0]['download_url']
        with urllib.request.urlopen(src,timeout=25) as response: data=response.read(SIZE+1)
    else:
        assert path.stat().st_size==SIZE
        data=path.read_bytes()
    assert len(data)==SIZE and sha256(data).hexdigest()==SHA, 'Unknown data version'
    return data


def read_public_views(payload):
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        assert sum(m.file_size for m in z.infolist())<240_000_000
        assert not any(m.flag_bits&1 or 'vbaproject' in m.filename.lower() for m in z.infolist())
        workbook=ET.fromstring(z.read('xl/workbook.xml'))
        assert [(s.get('name'),s.get('sheetId')) for s in workbook.find(NS+'sheets')]==[('Sheet1','1'),('Urine Volume','2')]
        strings=[''.join(t.text or '' for t in si.iter(NS+'t')) for si in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        with z.open('xl/worksheets/sheet1.xml') as sheet:
            it=(el for _,el in ET.iterparse(sheet,events=('end',)) if el.tag==NS+'row')
            header=next(it);assert header.get('r')=='1'; labels={}
            for c in header.findall(NS+'c'):
                assert c.get('t')=='s';labels[re.match('[A-Z]+',c.get('r'))[0]]=strings[int(c.findtext(NS+'v'))].strip()
            assert len(labels)==502
            allkeys=set(); cols=defaultdict(list); samples_total=0
            for col,label in labels.items():
                if col=='A':continue
                m=ALL_TAGS.fullmatch(label);assert m is not None,'Unrecognized sample label. Do not print it.'
                allkeys.add(m[1]);samples_total+=1
                if (m:=FIRST_WEEK.fullmatch(label)):cols[m[1],int(m[2])].append(col)
            days=sorted({d for _,d in cols}); persons=sorted({k for k,_ in cols}); triples=list(combinations(days,3))
            if not triples:raise ValueError('Too few nominal days for the primary estimand')
            eligible=lambda triple:[k for k in persons if all((k,d) in cols for d in triple)]
            triple=min(triples,key=lambda t:(-len(eligible(t)),-(t[2]-t[0]),t)); keys=eligible(triple)
            audit={'sample_columns':samples_total,'all_distinct_patient_tokens':len(allkeys),
                   'first_week_day_columns':sum(map(len,cols.values())),'non_first_week_day_columns':samples_total-sum(map(len,cols.values())),
                   'first_week_distinct_tokens':len(persons),'day_label_patient_counts':{d:sum((k,d) in cols for k in persons) for d in days},
                   'triplet_nominal_days':list(triple),'triplet_complete_keys':len(keys)}
            if len(keys)<MIN_PEOPLE:raise ValueError('Not enough complete keys for the locked comparison: '+json.dumps(audit))
            selected=[c for k in keys for d in triple for c in cols[k,d]]; ix={c:j for j,c in enumerate(selected)}
            assert len(ix)==len(selected); audit['selected_sample_columns']=len(selected);audit['replicate_columns_collapsed']=len(selected)-3*len(keys)
            measurements=[];formulas=0;names=[]
            for rownum,row in enumerate(it,2):
                assert int(row.get('r'))==rownum
                values=np.full(len(ix),np.nan); feature=None
                for c in row.findall(NS+'c'):
                    col=re.match('[A-Z]+',c.get('r'))[0];v=c.findtext(NS+'v')
                    if col=='A':
                        if v is not None and c.get('t')=='s':feature=strings[int(v)].strip()
                        continue
                    if col not in ix:continue
                    if c.find(NS+'f') is not None:formulas+=1  # Never evaluate; only a cached numeric value is permitted.
                    if v is not None and c.get('t','n')=='n':values[ix[col]]=float(v)
                assert feature is not None,'Missing feature label'
                names.append(feature);measurements.append(values);row.clear()
    a=np.array(measurements,dtype=np.float64).T
    assert a.shape==(len(selected),2901);audit.update(n_feature_rows=a.shape[1],distinct_feature_labels=len(set(names)),selected_cached_formulas=formulas,
        nonfinite_selected_entries=int((~np.isfinite(a)).sum()),negative_selected_entries=int((a<0).sum()))
    if audit['nonfinite_selected_entries'] or audit['negative_selected_entries'] or np.any(a.sum(axis=1)<=0):
        raise ValueError('Locked nonnegative-complete-profile gate failed. No score. Aggregate audit: '+json.dumps(audit))
    # Keep aligned feature rows even when human-readable names coincide; never collapse just by name.
    a=a/a.sum(axis=1,keepdims=True)
    cube=np.array([[a[[ix[c] for c in cols[k,d]]].mean(axis=0) for d in triple] for k in keys]);assert cube.shape==(len(keys),3,2901)
    assert np.allclose(cube.sum(axis=2),1,rtol=0,atol=1e-12)
    return cube,triple,audit


def tv(a,b):
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    assert np.all(a>=0) and np.all(b>=0) and np.allclose(a.sum(-1),1,atol=1e-12,rtol=0) and np.allclose(b.sum(-1),1,atol=1e-12,rtol=0)
    val=.5*np.abs(a-b).sum(axis=-1);assert np.all((val>=0)&(val<=1+1e-12));return val


def shift(anchor,trend):
    y=np.maximum(anchor+trend,0);tot=y.sum(axis=-1,keepdims=True);assert np.all(tot>0);return y/tot


def predict_one(history,ref_anchor,ref_target,future=None,weight=None):
    # The target spectrum is not an input. The only two-sided method must be requested explicitly.
    p={'carry_forward':history,'other_people_reference':ref_target,'canonical_shift':shift(history,ref_target-ref_anchor)}
    if future is not None:
        assert 0<weight<1;p['two_sided_linear']=(1-weight)*history+weight*future
    return p


def scores(cube,triple):
    n=len(cube);tasks={};w=(triple[1]-triple[0])/(triple[2]-triple[0]);assert n>=MIN_PEOPLE
    for task,at,target in [('middle',0,1),('last',1,2)]:
        losses=defaultdict(list)
        for i in range(n):
            # Explicitly exclude *all* data of the target person from reference means.
            others=np.arange(n)!=i
            ra=cube[others,at].mean(axis=0); rb=cube[others,target].mean(axis=0)
            preds=predict_one(cube[i,at],ra,rb,cube[i,2] if task=='middle' else None,w if task=='middle' else None)
            for name,pred in preds.items():losses[name].append(float(tv(pred,cube[i,target])))
        base=np.array(losses['carry_forward']);summary={}
        for name,err in losses.items():
            e=np.array(err);delta=e-base
            wins=int((delta< -TIE_TOL).sum());loss=int((delta>TIE_TOL).sum());ties=n-wins-loss
            summary[name]={'n_people':n,'mean_TV':round(float(e.mean()),8),'median_TV':round(float(np.median(e)),8),
              'paired_mean_delta_vs_carry':round(float(delta.mean()),8),'wins_ties_losses_vs_carry':[wins,ties,loss]}
        tasks[task]=summary
    return tasks


def checks():
    # Analytically known distributions, not clinical data or model training.
    x=np.array([1.,0.]);y=np.array([0.,1.]);mid=np.array([.5,.5]);assert tv(x,y)==1 and tv(x,x)==0 and tv(mid,x)==.5
    assert np.array_equal(shift(x,np.zeros(2)),x)
    a=predict_one(x,x,mid,y,.5);b=predict_one(x,x,mid);assert tv(a['two_sided_linear'],mid)==0
    assert all(np.array_equal(a[k],b[k]) for k in b) and 'two_sided_linear' not in b


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('--local-public-xlsx',type=Path);arg.add_argument('--check-only',action='store_true');opt=arg.parse_args();checks()
    if opt.check_only:print(json.dumps({'arithmetic_selfcheck':'pass'}))
    else:
        cube,days,audit=read_public_views(retrieve(opt.local_public_xlsx));result=scores(cube,days)
        print(json.dumps({'scope':'Exploratory public urine relative-profile masking only; no clinical target', 'data_doi':DOI,'sha256':SHA,'python':platform.python_version(),
              'numpy':np.__version__,'defusedxml':defusedxml.__version__,'tie_tolerance':TIE_TOL,'audit':audit,'scores':result},sort_keys=True,allow_nan=False))
