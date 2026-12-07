"""Bounded, read-only public source adapters. No extraction, patient-row export, or cohort linkage."""
import concurrent.futures
import csv,gzip,hashlib,io,json,re,struct,tarfile,zipfile,zlib
import urllib.request as http
from collections import Counter
from pathlib import PurePosixPath

# Versioned microbiome payloads, not the unrelated nested MAG archive.
MICRO_PREFIX = 'Kidney_transplant_multiomics_data/'
MICRO_MEMBERS = {
    '01_metadata/Sample_metadata.xlsx':'e0ca9161d8c8d42f4335e6d4592dbf693295cc8ab2ac22b44e8acf368934d29b',
    '02_taxonomic_profiles/gut_species_relative_abundance.tsv':'ad2d427e705d41a4e710561254c26d6d7b9f72e87a6cec750b7fd6ab3fb4a56b',
    '02_taxonomic_profiles/oral_species_relative_abundance.tsv':'c1d10a1aeda08ce6b19f62e96b95a42d653e493050e580f344db2ef3dd8171c9',
}
import numpy as np
import pandas as pd
from defusedxml import ElementTree as ET

SEED=27181
NS='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'

def fetch(url,cap):
    with http.urlopen(url,timeout=45) as r:b=r.read(cap+1)
    if len(b)>cap:raise ValueError('unexpected resource size')
    return b

def rng_bytes(url,start,end,total):
    req=http.Request(url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
    with http.urlopen(req,timeout=40) as r:
        if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{total}':raise ValueError('server did not honor exact byte range; refusing full or mismatched transfer')
        b=r.read(end-start+2)
    if len(b)!=end-start+1:raise ValueError('truncated ranged object')
    return b

def sha(b):return hashlib.sha256(b).hexdigest()

def xlsx_tables(raw,headers_only=False):
    """Read numeric/string cells, keyed by their actual column offsets, never execute formulas or macros."""
    ans=[]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if sum(v.file_size for v in z.infolist())>200_000_000 or any('vbaproject' in n.lower() for n in z.namelist()):raise ValueError('unsupported workbook')
        ss=[]
        if 'xl/sharedStrings.xml' in z.namelist():ss=[''.join(t.text or '' for t in x.iter(NS+'t')) for x in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        for n in sorted(k for k in z.namelist() if re.fullmatch(r'xl/worksheets/sheet\d+\.xml',k)):
            rows=[];dimension=None
            with z.open(n) as b:
                for _,r in ET.iterparse(b,events=('end',)):
                    if r.tag==NS+'dimension':dimension=r.get('ref')
                    if r.tag!=NS+'row':continue
                    vals={}
                    for c in r.findall(NS+'c'):
                        col=re.match(r'[A-Z]+',c.get('r'))[0];j=0
                        for ch in col:j=j*26+ord(ch)-64
                        v=c.findtext(NS+'v');t=c.get('t','n')
                        if t=='s' and v is not None:v=ss[int(v)]
                        elif t=='inlineStr':v=''.join(a.text or '' for a in c.iter(NS+'t'))
                        vals[j-1]=v
                    # Excel may serialize styled empty rows before the header or whole empty sheets.
                    if not any(v is not None and str(v).strip() for v in vals.values()):
                        r.clear();continue
                    rows.append(vals);r.clear()
                    if headers_only:break
            if rows:
                head=[str(rows[0].get(i) or '').strip() for i in range(max(rows[0])+1)];ans.append((dimension,head,[[r.get(i) for i in range(len(head))] for r in rows[1:]]))
    return ans

def uae_data():
    url='https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0199920.s002';b=fetch(url,150000);assert sha(b)=='cdc0e0092934f73d1ab692a6f83b379c64943b4e0e76f8198d12aabdb1b76c58';_,h,v=xlsx_tables(b)[0];d=pd.DataFrame(v,columns=h);assert len(d)==491 and d.StudyID.nunique()==491
    return d,sha(b)

def metadata(acc):
    base='https://ftp.ncbi.nlm.nih.gov/geo/series/'+acc[:-3]+'nnn/'+acc+'/';b=fetch(base+'matrix/'+acc+'_series_matrix.txt.gz',500000);rows={};diag=None
    for row in csv.reader(io.StringIO(gzip.decompress(b).decode('utf-8-sig')),delimiter='\t'):
        if not row:continue
        if row[0]=='!Sample_characteristics_ch1' and row[1].lower().startswith('diagnosis:'):diag=[v.split(':',1)[1].strip() for v in row[1:]]
        elif row[0] in ['!Sample_geo_accession','!Sample_title']:rows[row[0]]=row[1:]
    ids=rows['!Sample_geo_accession'];assert len(set(ids))==len(ids)==len(diag);return base,ids,diag,rows['!Sample_title'],sha(b)

# GPL19223 IDs/labels from the public platform SOFT record. These are regulator-family/target annotations,
# NOT measurements of functional target repression or complement activation.
MIR={'let7_RAS_family':{'MIMAT0000062':'let-7a-5p','MIMAT0000063':'let-7b-5p','MIMAT0000064':'let-7c'},
     'miR29_ECM_family':{'MIMAT0000086':'miR-29a-3p','MIMAT0000100':'miR-29b-3p','MIMAT0000681':'miR-29c-3p'},
     'miR200_ZEB_EMT_family':{'MIMAT0000682':'miR-200a-3p','MIMAT0000318':'miR-200b-3p','MIMAT0000617':'miR-200c-3p'}}
RNA={'C1q_recognition_transcripts':{'ENSG00000173372':'C1QA','ENSG00000173369':'C1QB','ENSG00000159189':'C1QC'},
     'complement_regulation_and_common':{'ENSG00000000971':'CFH','ENSG00000205403':'CFI','ENSG00000125730':'C3'},
     'cytotoxic_T_context':{'ENSG00000198851':'CD3E','ENSG00000100453':'GZMB','ENSG00000180644':'PRF1'},
     'interferon_chemokines':{'ENSG00000138755':'CXCL9','ENSG00000169245':'CXCL10','ENSG00000115415':'STAT1'}}

def geo_data(acc):
    base,ids,diag,titles,metasha=metadata(acc); panel=MIR if acc=='GSE230858' else RNA;features=[v for z in panel.values() for v in z];genes=[v for z in panel.values() for v in z.values()];grp=[g for g,z in panel.items() for _ in z];mapping=dict(zip(features,range(len(features))));audit={'accession':acc,'diagnosis_counts':dict(Counter(diag)),'n_samples':len(ids),'metadata_sha256':metasha,'panel':panel}
    if acc=='GSE230858':
        b=fetch(base+'suppl/GSE230858_processed_data.txt.gz',400000);assert sha(b)=='bd5557217cf89bb06190f98860cbbbbab364b01b9cb1b395323d4e72c808f22c';fl=fetch(base+'suppl/filelist.txt',30000);m={}
        for row in csv.DictReader(io.StringIO(fl.decode()),delimiter='\t'):
            hit=re.fullmatch(r'(GSM\d+)_(.+)\.RCC\.gz',row['Name'],re.I)
            if hit:
                if hit[2] in m:raise ValueError('ambiguous RCC header')
                m[hit[2]]=hit[1]
        vals=pd.read_csv(io.BytesIO(gzip.decompress(b)),sep='\t',index_col=0);assert vals.index.is_unique and len(m)==len(ids) and all(c in m for c in vals.columns);vals.columns=[m[c] for c in vals.columns];assert set(vals.columns)==set(ids) and vals.columns.is_unique
        arr=vals.loc[features,ids].T.to_numpy(float);assert len(set(titles))==108;labels=np.array([z in ('TCMR','aABMR') for z in diag],int);audit.update(file_sha256=sha(b),mapping_sha256=sha(fl),input_features=len(vals),grouping='108 distinct Patient titles in 108-recipient discovery cohort; explicit RCC stem -> GSM join, no positional matching',source=base+'suppl/GSE230858_processed_data.txt.gz');groups=np.asarray(titles)
    else:
        # GEO supplies FPKM-like deposited expression per sample, not an expression series_matrix payload.
        sz=17_653_760;url=base+'suppl/GSE142667_RAW.tar';spans=[(i,min(i+1048575,sz-1)) for i in range(0,sz,1048576)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:b=b''.join(pool.map(lambda r:rng_bytes(url,*r,sz),spans))
        assert len(b)==sz;vals={};counts=[]
        with tarfile.open(fileobj=io.BytesIO(b),mode='r:') as tf:
            for m in tf:
                if not m.isfile():continue
                hit=re.fullmatch(r'(GSM\d+)_.+\.txt\.gz',PurePosixPath(m.name).name)
                if not hit or m.size>1500000 or hit[1] in vals:raise ValueError('unexpected RNA member')
                with gzip.GzipFile(fileobj=tf.extractfile(m)) as gz:r=gz.read(9000001)
                if len(r)>9000000:raise ValueError('RNA member exceeds bound')
                v=np.full(len(features),np.nan);ss=r.splitlines();assert ss[0].startswith(b'tracking_id\t')
                for ln in ss[1:]:
                    gene,_,value=ln.partition(b'\t');k=mapping.get(gene.split(b'.',1)[0].decode())
                    if k is not None:
                        if np.isfinite(v[k]):raise ValueError('ambiguous Ensembl gene mapping')
                        v[k]=float(value)
                vals[hit[1]]=v;counts.append(len(ss)-1)
        assert set(vals)==set(ids) and len(vals)==57;arr=np.array([vals[i] for i in ids]);labels=np.array(['no rejection' not in z.lower() for z in diag],int);groups=None;audit.update(file_sha256=sha(b),features_per_file_minmax=[min(counts),max(counts)],source=url,grouping='57 specimens from 53 recipients; published matrix lacks verified recipient crosswalk. Descriptive positive-weight perturbations only: NO patient CV or performance claim.')
    assert np.isfinite(arr).all() and np.min(arr)>=0 and len(arr)==len(labels);return np.log1p(arr),labels,groups,genes,np.array(grp),audit


def matrix_metadata_audit(rows,sample_ids):
    """Exact IDs only. Return matrix orientation/coverage counts, never an ID or an expression value."""
    seen=set();first=set();cols=set();matched=0;num_rows=num=neg=zero=0
    for row in rows:
        hit={c:str(v).strip() for c,v in row.items() if str(v).strip() in sample_ids};seen.update(hit.values())
        if 'A' in hit:first.add(hit['A'])
        if len(hit)>matched and len(hit)>=2:
            cols=set(hit);matched=len(set(hit.values()));continue
        values=[]
        for c in cols:
            v=row.get(c)
            if isinstance(v,(int,float)) and np.isfinite(v):values.append(v)
        if values:
            num_rows+=1;num+=len(values);neg+=sum(v<0 for v in values);zero+=sum(v==0 for v in values)
    return {'matched_header_sample_IDs':matched,'anywhere_distinct_exact_ID_matches':len(seen),'first_column_distinct_exact_ID_matches':len(first),'numeric_profile_rows':num_rows,'numeric_entries_under_matched_headers':num,'negative_entries_under_matched_headers':neg,'zero_entries_under_matched_headers':zero}


def matrix_sheets(raw,ids):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert sum(f.file_size for f in z.infolist())<200_000_000;ss=[]
        if 'xl/sharedStrings.xml' in z.namelist():ss=[''.join(t.text or '' for t in x.iter(NS+'t')) for x in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        def rows(f):
            for _,r in ET.iterparse(f,events=('end',)):
                if r.tag!=NS+'row':continue
                a={}
                for c in r.findall(NS+'c'):
                    col=re.match('[A-Z]+',c.get('r'))[0];v=c.findtext(NS+'v');kind=c.get('t','n')
                    if kind=='inlineStr':a[col]=''.join(t.text or '' for t in c.iter(NS+'t'))
                    elif v is not None:a[col]=ss[int(v)] if kind=='s' else float(v) if kind=='n' else None
                yield a;r.clear()
        out={}
        for n in [n for n in z.namelist() if re.fullmatch(r'xl/worksheets/sheet\d+\.xml',n)]:
            with z.open(n) as f:out[n]=matrix_metadata_audit(rows(f),ids)
        return out


def microbiome_members():
    """Read the record, central directory and EXACT compressed spans of three allowed members."""
    meta = json.loads(fetch('https://zenodo.org/api/records/22580950',1_200_000))
    ff, = meta['files']; url, size = ff['links']['self'], ff['size']
    if (ff['key'] != 'Kidney_transplant_multiomics_data.zip' or size != 1258736229 or
            ff['checksum'] != 'md5:ae9f01a055202574607a4f45f9264a96' or meta['metadata']['license']['id'] != 'cc-by-4.0'):
        raise ValueError('unexpected Zenodo release')
    tail = rng_bytes(url,size-65557,size-1,size)
    end = tail.rfind(b'PK\x05\x06')
    if end < 0: raise ValueError('ZIP directory missing')
    n, cdsize, off = struct.unpack_from('<4s4H2LH',tail,end)[4:7]
    start = off - (size-len(tail)); cursor = start
    if start < 0 or start+cdsize != end: raise ValueError('ZIP directory outside verified range')
    payloads, audit = {}, {}
    for _ in range(n):
        a = struct.unpack_from('<4s6H3I5H2I',tail,cursor)
        if a[0] != b'PK\x01\x02': raise ValueError('invalid central header')
        nl,el,cl = a[10:13]; name = tail[cursor+46:cursor+46+nl].decode('utf-8'); cursor += 46+nl+el+cl
        if not name.startswith(MICRO_PREFIX) or name[len(MICRO_PREFIX):] not in MICRO_MEMBERS: continue
        rel = name[len(MICRO_PREFIX):]; meth,crc,cs,us,at = a[4],a[7],a[8],a[9],a[-1]
        if rel in payloads or meth not in (0,8) or not 0<cs<250000 or not 0<us<2_000_000: raise ValueError('unexpected microbiome member')
        header = struct.unpack('<4s5H3I2H',rng_bytes(url,at,at+29,size)); ln,ex = header[-2:]
        if header[0]!=b'PK\x03\x04' or header[3]!=meth or ln!=len(name.encode()) or ex>65535: raise ValueError('local header mismatch')
        if rng_bytes(url,at+30,at+29+ln,size) != name.encode(): raise ValueError('local member name mismatch')
        pos=at+30+ln+ex; raw=rng_bytes(url,pos,pos+cs-1,size)
        if meth==8:
            inflate=zlib.decompressobj(-15); data=inflate.decompress(raw,us+1)
            if not inflate.eof or inflate.unused_data or inflate.unconsumed_tail: raise ValueError('unexpected deflate stream')
        else: data=raw
        digest=sha(data)
        if len(data)!=us or zlib.crc32(data)!=crc or digest!=MICRO_MEMBERS[rel]: raise ValueError('member hash/size mismatch')
        payloads[rel]=data; audit[rel]={'sha256':digest,'crc32':format(crc,'08x'),'compressed_bytes':cs,'uncompressed_bytes':us}
    if cursor!=end or set(payloads)!=set(MICRO_MEMBERS): raise ValueError('incomplete or ambiguous directory')
    return payloads, {'members':audit,'archive_bytes':size,'provider_md5_not_recomputed':ff['checksum'],'MAG_payload_requested':False}


def join_microbiome(meta, raw, site):
    """Align by exact sample ID before exclusion or transpose; no fuzzy identity or imputed days."""
    d=meta.loc[meta.Sample_type==site].copy()
    ids=d['Sample ID']; header=next(csv.reader(io.StringIO(raw.splitlines()[0].decode('utf-8-sig')),delimiter='\t'))[1:]
    if ids.isna().any() or ids.duplicated().any() or len(header)!=len(set(header)) or set(header)!=set(ids):
        raise ValueError('sample identifiers are missing, duplicated or not an exact matrix/metadata match')
    table=pd.read_csv(io.BytesIO(raw),sep='\t',index_col=0)
    if not table.index.is_unique or table.index.hasnans: raise ValueError('ambiguous taxon axis')
    x=table.loc[:,ids].to_numpy(dtype=float).T
    if not np.isfinite(x).all() or np.any(x<0): raise ValueError('negative or nonfinite abundance')
    mass=x.sum(1); d['day']=pd.to_numeric(d.NominalDay,errors='coerce'); valid=np.isfinite(d.day)
    d['source_row']=np.arange(len(d)); stages=['Pre','Post_1M-','Post_1-3M','Post_6M+']
    counted=lambda s:{str(k):int(v) for k,v in s.value_counts(dropna=False).sort_index().items()}
    if d.groupby('PatientID').Cohort.nunique().gt(1).any(): raise ValueError('patient identifiers ambiguous across cohorts')
    audit={'header_matches':len(header),'metadata_rows':len(d),'taxa':x.shape[1],'distinct_people_before_filter':d.PatientID.nunique(),
           'zero_mass_specimens':int((mass==0).sum()),'all_zero_taxa_retained':int((x==0).all(0).sum()),'preclosure_mass_range':[mass.min(),mass.max()],
           'without_numeric_day':int((~valid).sum()),'pre_missing_day':int((d.Group.eq('Pre')&~valid).sum()), 'missing_patient':int(d.PatientID.isna().sum()),
           'source_cohorts':counted(d.Cohort),'source_groups':counted(d.Group),'source_days':counted(d.day.fillna(-1).map(lambda v:'missing' if v==-1 else str(v))),
           'healthy_excluded':int(d.Group.eq('Healthy').sum())}
    d=d.loc[valid & d.PatientID.notna() & d.Group.isin(stages) & (mass>0)].copy()
    if d.duplicated(['PatientID','day']).any(): raise ValueError('duplicate numeric recipient day; no unverified averaging')
    d=d.loc[d.groupby('PatientID').day.transform('nunique')>=2].sort_values(['PatientID','day'])
    k=d.source_row.to_numpy(); audit.update(eligible_people=d.PatientID.nunique(),eligible_specimens=len(d),eligible_cohorts=counted(d.Cohort),eligible_days=counted(d.day),eligible_stage_counts=counted(d.Group))
    return x[k]/mass[k,None], d.PatientID.to_numpy(), d.day.to_numpy(float), d.Group.to_numpy(), audit


def zenodo_microbiome():
    import itertools
    from compositional_v2 import forecast,specification
    payloads,source=microbiome_members(); _,head,body=xlsx_tables(payloads['01_metadata/Sample_metadata.xlsx'])[0]
    md=pd.DataFrame(body,columns=head)
    if len(md)!=474 or md['Sample ID'].duplicated().any() or md.PatientID.nunique()!=144: raise ValueError('metadata release count mismatch')
    out={'source':'https://doi.org/10.5281/zenodo.22580950','license':'CC BY 4.0','archive':source,'design':specification(),
         'metadata_people':md.PatientID.nunique(),'metadata_rows':len(md),'sites':{},
         'scope':'Renal-transplant gut/oral compositional replication, separately refit by site. Not serum metabolomics, urinary EVs, clinical endpoints, or transfer of trained urine rates. Cohorts pooled within site; recipients never split. Numeric NominalDay required; Pre is not assigned day 0.'}
    for site,expected in [('Gut',228),('Oral',246)]:
        p,who,t,stage,a=join_microbiome(md,payloads[f'02_taxonomic_profiles/{site.lower()}_species_relative_abundance.tsv'],site)
        if a['header_matches']!=expected: raise ValueError('site count mismatch')
        blocks={x+'->'+y:(lambda i,j,left=x,right=y:(stage[i]==left)&(stage[j]==right)) for x,y in itertools.combinations_with_replacement(['Pre','Post_1M-','Post_1-3M','Post_6M+'],2)}
        out['sites'][site]={'audit':a,**forecast(p,who,t,include_memory=False,blocks=blocks)}
    return out


def zenodo_schema(inspect_matrices=False):
    meta=json.loads(fetch('https://zenodo.org/api/records/22580950',1200000));ff=meta['files'][0];url=ff['links']['self'];sz=ff['size'];assert meta['metadata']['license']['id']=='cc-by-4.0' and sz==1258736229
    tail=rng_bytes(url,sz-65557,sz-1,sz);e=tail.rfind(b'PK\x05\x06');a=struct.unpack_from('<4s4H2LH',tail,e);n,cdsz,off=a[4:7];i=off-(sz-len(tail));entries={}
    for _ in range(n):
        a=struct.unpack_from('<4s6H3I5H2I',tail,i);assert a[0]==b'PK\x01\x02';nl,el,cl=a[10:13];name=tail[i+46:i+46+nl].decode('utf-8');entries[name]=(a[4],a[7],a[8],a[9],a[-1]);i+=46+nl+el+cl
    assert i-(off-(sz-len(tail)))==cdsz
    def member(name):
        meth,crc,cs,us,start=entries[name];assert us<8_000_000 and cs<6_000_000
        # Single bounded range for small metadata; do not fetch the unrelated genomic archive.
        stop=min(sz-1,start+30+len(name.encode())+256+cs-1)
        if cs>500000:
            spans=[(i,min(i+262143,stop)) for i in range(start,stop+1,262144)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:block=b''.join(pool.map(lambda r:rng_bytes(url,*r,sz),spans))
        else:block=rng_bytes(url,start,stop,sz)
        h=struct.unpack_from('<4s5H3I2H',block);assert h[0]==b'PK\x03\x04';pos=30+h[-1]+h[-2];raw=block[pos:pos+cs];assert len(raw)==cs;data=zlib.decompress(raw,-15) if meth==8 else raw;assert len(data)==us and zlib.crc32(data)==crc;return data
    wk=[s for s in entries if s.endswith('.xlsx') and ('05_metabolomics/' in s or '01_metadata/' in s)];assays=[s for s in wk if 'processed.xlsx' in s];metadata=[s for s in wk if s not in assays];aud={};sample_sets=[];meta_vals={};headers={}
    for name in metadata:
        data=member(name);dim,head,body=xlsx_tables(data)[0];short=PurePosixPath(name).name
        if head[0].startswith('Supplementary Table'):
            head=[str(k or '').strip() for k in body[0]];body=body[1:]
        if not all(head) or len(set(head))!=len(head):raise ValueError('unresolved metadata field names')
        df=pd.DataFrame(body,columns=head).replace('',np.nan).dropna(how='all');meta_vals[short]=df
        aud[short]={'uncompressed_member_sha256':sha(data),'worksheet_dimension':dim,'column_names':head,'metadata_rows':len(df),'distinct_nonmissing_by_field':{k:int(df[k].nunique()) for k in head}}
    main=meta_vals['Sample_metadata.xlsx'];md=meta_vals['metabolomics_sample_metadata.xlsx'];assert {'PatientID','Sample ID','NominalDay'}<=set(main.columns)
    aud['Sample_metadata.xlsx']['people_with_multiple_nominal_days_in_main_metadata']=int((main.groupby('PatientID').NominalDay.nunique()>1).sum());aud['Sample_metadata.xlsx']['sample_type_count']=int(main.Sample_type.nunique());
    # Exact-token intersection only. Never infer serum-to-person identity by fuzzy IDs across biospecimens.
    aud['metabolomics_sample_metadata.xlsx']['exact_overlap_to_main_sample_ID_by_field']={k:len(set(md[k].dropna().astype(str))&set(main['Sample ID'].dropna().astype(str))) for k in md}
    for name in assays:
        short=PurePosixPath(name).name;aud[short]={'compressed_bytes':entries[name][2],'uncompressed_bytes':entries[name][3],'zip_crc32':format(entries[name][1],'08x'),'payload_read':False}
    if inspect_matrices:
        ids=set(md['Sample ID'].dropna().astype(str));assert len(ids)==226
        for name in assays:
            raw=member(name);q=aud[PurePosixPath(name).name];q.update(payload_read=True,sha256=sha(raw),sheet_schema=matrix_sheets(raw,ids))
    readme=member(next(n for n in entries if n.endswith('/README.txt')));aud['README.txt']={'sha256':sha(readme),'bytes':len(readme),'mentions_both_serum_modes':all(s in readme.decode('utf8','replace').lower() for s in ['serum','positive','negative'])}
    return {'source':'https://doi.org/10.5281/zenodo.22580950','license':'CC BY 4.0','archive_size':sz,'provider_md5_not_recomputed_for_entire_archive':ff.get('checksum'),'zip_entries':n,'serum_assays':[PurePosixPath(n).name for n in assays],'metadata_workbooks':[PurePosixPath(n).name for n in metadata],'audited_members':aud,'status':'Schema/metadata only; verified selected ZIP members by CRC and SHA256. Subject-time replication requires a validated crosswalk and compatible time units and ion modes. Not urinary EVs; no trained serum result; unrelated MAG payload not requested.'}
