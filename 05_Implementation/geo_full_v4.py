"""Exact public GEO header joins, checked payloads; only aggregates leave the experiment."""
import csv,gc,gzip,io,re,tarfile
from pathlib import PurePosixPath
import numpy as np
import pandas as pd
from public_sources import fetch,rng_bytes,sha,metadata,MIR


def reference_axis(axes, width):
    """First deposited identifier schema of the specified width; no labels or expression."""
    for axis in axes:
        if not axis.is_unique or axis.hasnans:raise ValueError('ambiguous transcript identifiers')
        if len(axis)==width:return axis
    raise ValueError('no transcript member has the required panel width')


def aligned_values(frame, axis):
    if frame.shape[1]!=1 or not frame.index.is_unique or frame.index.hasnans:
        raise ValueError('ambiguous transcript axis')
    positions=frame.index.get_indexer(axis)
    if (positions<0).any():raise ValueError('required transcript missing; not imputing')
    return frame.iloc[positions,0].to_numpy(float)


def member_payload(tar, member):
    if member.size>1500000:raise ValueError('unexpected RNA member size')
    with gzip.GzipFile(fileobj=tar.extractfile(member)) as gz:raw=gz.read(9000001)
    if len(raw)>9000000:raise ValueError('member exceeds bound')
    return raw


def full_data(acc):
    base,ids,diag,titles,meta=metadata(acc)
    if acc=='GSE230858':
        b=fetch(base+'suppl/GSE230858_processed_data.txt.gz',400000);fl=fetch(base+'suppl/filelist.txt',30000);mapping={}
        for row in csv.DictReader(io.StringIO(fl.decode()),delimiter='\t'):
            hit=re.fullmatch(r'(GSM\d+)_(.+)\.RCC\.gz',row['Name'],re.I)
            if hit:
                if hit[2] in mapping:raise ValueError('ambiguous filename stem')
                mapping[hit[2]]=hit[1]
        digest=sha(b);assert digest=='bd5557217cf89bb06190f98860cbbbbab364b01b9cb1b395323d4e72c808f22c' and sha(fl)=='1f55b4a584d4a30eff17eee7ee63688f1789403c0f2515a0cad6157a655584cb';v=pd.read_csv(io.BytesIO(gzip.decompress(b)),sep='\t',index_col=0);v.columns=[mapping[k] for k in v.columns];assert set(v.columns)==set(ids) and v.columns.is_unique and v.index.is_unique and len(set(titles))==len(ids);x=v.loc[:,ids].T.to_numpy(float);panel=v.index.get_indexer([k for family in MIR.values() for k in family]);assert (panel>=0).all();groups=np.asarray(titles);label=np.isin(diag,['TCMR','aABMR']).astype(int);del v,b,fl
    elif acc=='GSE142667':
        size=17653760;url=base+'suppl/GSE142667_RAW.tar';b=b''.join(rng_bytes(url,i,min(i+1048575,size-1),size) for i in range(0,size,1048576));digest=sha(b);assert digest=='88266c233c808eac2bfc8a27bae807380d2b0f73c495f29a5e067f5f6d205fc6';axis=None;rows={}
        with tarfile.open(fileobj=io.BytesIO(b),mode='r:') as tar:
            members=[m for m in tar if m.isfile()];extras=set();widths=[]
            def schemas():
                for m in members:
                    ids_only=pd.read_csv(io.BytesIO(member_payload(tar,m)),sep='\t',usecols=['tracking_id'])
                    yield pd.Index(ids_only['tracking_id'])
            axis=reference_axis(schemas(),60448)
            for member in members:
                hit=re.fullmatch(r'(GSM\d+)_.+\.txt\.gz',PurePosixPath(member.name).name)
                if not hit or hit[1] in rows:raise ValueError('unexpected transcript member')
                frame=pd.read_csv(io.BytesIO(member_payload(tar,member)),sep='\t',index_col=0)
                if frame.index.name!='tracking_id':raise ValueError('missing transcript identifier header')
                rows[hit[1]]=aligned_values(frame,axis);widths.append(len(frame));extras.update(frame.index.difference(axis));del frame;gc.collect()
        assert set(rows)==set(ids);x=np.stack([rows[k] for k in ids]);del rows,b,axis;label=np.array(['no rejection' not in d.lower() for d in diag],int);groups=None;panel=None
    else:raise ValueError('unrecognized public series')
    if not np.isfinite(x).all() or (x<0).any():raise ValueError('unsupported expression scale')
    audit={'source_sha256':digest,'metadata_sha256':meta,'specimens':len(x),'deposited_features':x.shape[1]}
    if acc=='GSE142667':audit.update(member_feature_count_range=[min(widths),max(widths)],optional_identifiers_outside_reference=len(extras),axis_policy='Exact ID alignment to first deposited 60448-feature schema. Missing required or duplicate IDs are errors. Optional IDs are not imputed or screened.')
    gc.collect();return np.log1p(x),label,groups,panel,audit
