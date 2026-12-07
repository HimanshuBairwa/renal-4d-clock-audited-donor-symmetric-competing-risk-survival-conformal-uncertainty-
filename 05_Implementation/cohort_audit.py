"""Thoracic STAR inputs, in memory. Only aggregate outputs may leave the process."""
import csv
import hashlib
from pathlib import Path, PurePosixPath
import zipfile
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

SHA='f178dc45c1c2088866c7826972a302c2572187c601e22e47cf5129d593f2bf20'
ZIP=Path(r'C:/Users/kamle/Downloads/OPTN_STAR_CSV-20261129T043058Z-1-002.zip')
LOCI={'A':('RA','DA','RT_DA',{1,2,3,9,10,11,19,23,24,25,26,28,29,30,31,32,33,34,36,43,66,68,69,74,80}),
      'B':('RB','DB','RT_DB',{5,7,8,12,13,14,15,16,17,18,21,22,27,35,37,38,39,40,41,42,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,67,70,71,72,73,75,76,77,78,81,82}),
      'DR':('RDR','DDR','RT_DDR',set(range(1,19)))}


def group_splits(groups,n_splits,seed):
    g=np.asarray(groups);k=GroupKFold(n_splits=n_splits,shuffle=True,random_state=seed)
    if pd.isna(g).any():raise ValueError('Missing grouping key')
    # Sorted factorization preserves sklearn's sorted unique-group order. Integer membership
    # avoids the quadratic object-array np.isin path for ~150k string person IDs.
    codes=pd.factorize(g,sort=True)[0]
    for tr,te in k.split(np.zeros(len(g)),groups=codes):
        assert not np.intersect1d(codes[tr],codes[te]).size
        yield tr,te


def join_typing(visits,hla):
    if hla.key.duplicated().any():raise ValueError('Typing table is not one row per episode')
    merged=visits.merge(hla,on='key',how='left',validate='many_to_one',sort=False)
    assert len(merged)==len(visits)
    return merged


def mismatch(recipient,donor):
    """Count distinct donor serologic codes absent in recipient, not allele/eplet distance."""
    r,d=np.asarray(recipient,float),np.asarray(donor,float)
    if r.shape!=d.shape or r.ndim!=2 or r.shape[1]!=2:raise ValueError('two diploid columns required')
    ok=np.isfinite(r).all(1)&np.isfinite(d).all(1);m0=(d[:,0]!=r[:,0])&(d[:,0]!=r[:,1]);m1=(d[:,1]!=d[:,0])&(d[:,1]!=r[:,0])&(d[:,1]!=r[:,1]);return np.where(ok,m0.astype(int)+m1.astype(int),np.nan)


def _days(series,fmt):
    d=pd.to_datetime(series,format=fmt,errors='coerce');a=d.to_numpy(dtype='datetime64[D]').astype('int64').astype(float);a[d.isna().to_numpy()]=np.nan
    return a


def load(path=ZIP):
    path=Path(path)
    with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    if digest!=SHA:raise ValueError('Release digest changed; audit before reuse')
    col='PT_CODE TRR_ID_CODE TRR_FOL_ID_CODE PX_STAT GRF_STAT CREAT BMI EJFRAC FEV CHRONIC_DIAL PX_STAT_DATE VAL_DT_TRF MEASUREMENT_DATE GRF_FAIL_DATE RETXDATE'.split()
    with zipfile.ZipFile(path) as z:
        names={PurePosixPath(n).name:n for n in z.namelist()};assert len(names)==len(z.namelist())
        with z.open(names['THORACIC_FOLLOWUP_DATA.csv']) as f:v=pd.read_csv(f,usecols=col,dtype=str,keep_default_na=False)
        hcol=['TRR_ID_CODE','RT_DON_RETYP']+[prefix+i for rp,dp,rt,_ in LOCI.values() for prefix in (rp,dp,rt) for i in ('1','2')]
        with z.open(names['THORACIC_ADDTL_HLA.csv']) as f:h=pd.read_csv(f,usecols=hcol,dtype=str,keep_default_na=False)
    v.rename(columns={'TRR_ID_CODE':'key','PT_CODE':'pt','TRR_FOL_ID_CODE':'form'},inplace=True);h.rename(columns={'TRR_ID_CODE':'key'},inplace=True)
    if (v.pt=='').any() or (v.key=='').any() or v.groupby('key').pt.nunique().max()!=1:raise ValueError('Unresolved person/episode mapping')
    audit={'sha256':digest,'followup_rows':len(v),'episodes':v.key.nunique(),'people':v.pt.nunique(),'hla_rows':len(h),'hla_episodes':h.key.nunique(),'people_multiple_episodes':int((v.groupby('pt').key.nunique()>1).sum()),'linked_episodes':int(v.key.drop_duplicates().isin(h.key).sum()),'status_definition':'reported graft failure/retransplant versus reported death; thoracic mixed-organ stress test only'}
    for orig,dst in [('PX_STAT_DATE','status_day'),('GRF_FAIL_DATE','fail_day'),('RETXDATE','retx_day'),('MEASUREMENT_DATE','meas_day'),('VAL_DT_TRF','val_day')]:
        v[dst]=_days(v.pop(orig),'%d%b%Y:%H:%M:%S.%f' if dst=='val_day' else '%m/%d/%Y');audit['dated_'+dst]=int(v[dst].notna().sum())
    for orig,dst in [('CREAT','creat'),('BMI','bmi'),('EJFRAC','ef'),('FEV','fev')]:
        val=pd.to_numeric(v.pop(orig),errors='coerce');v[dst]=val.where((val>0)&np.isfinite(val))
    v['dial']=v.pop('CHRONIC_DIAL').map({'Y':1.,'N':0.});v['avail']=v[['status_day','val_day','meas_day']].max(axis=1).where(v.status_day.notna()&v.val_day.notna());v['lag']=v.avail-v.status_day
    t=h[['key','RT_DON_RETYP']].copy();diff=[]
    for locus,(rp,dp,rt,ok) in LOCI.items():
        def pair(prefix):
            pair=h[[prefix+'1',prefix+'2']].apply(pd.to_numeric,errors='coerce');return pair.where(pair.isin(ok)).to_numpy(float)
        r,d,d2=pair(rp),pair(dp),pair(rt);t['mm_'+locus]=mismatch(r,d);t['rt_'+locus]=mismatch(r,d2)
        diff.append(np.isfinite(d).all(1)&np.isfinite(d2).all(1)&np.any(np.sort(d,axis=1)!=np.sort(d2,axis=1),axis=1))
    t['discrepant']=np.any(diff,axis=0);t['complete_pair']=t[['mm_'+k for k in LOCI]+['rt_'+k for k in LOCI]].notna().all(axis=1)
    audit['retyped_Y']=int(h.RT_DON_RETYP.eq('Y').sum());audit['complete_Y_discrepant']=int((t.RT_DON_RETYP.eq('Y')&t.complete_pair&t.discrepant).sum());audit['HLA_timing']='No timestamp. Initial typing is a separate as-if-baseline analysis. Retyping used for contrasts only.'
    return v,t,audit
