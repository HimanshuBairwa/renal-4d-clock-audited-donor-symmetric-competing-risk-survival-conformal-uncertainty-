from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .archives import StarExport, auxiliary_audit, sha256 as file_sha256
from .contracts import assign_folds, components, kdpi, number, stratified_sample
from .release import atomic_json
from .registry_inputs import DONOR_DIABETES_HISTORY, HISTORY_ARRAYS, deceased_donor_inputs, ragged_history, thoracic_inputs
from .star_data import (KINDS, CHUNKS, YESNO, _mapped, cni_next_visit, exact_pairs, inception, kidney_audit, kidney_crossmatch,
                        living_data, numeric_key, project, thoracic_forms, thoracic_views)


SCHEMA = 'pan-optn-cache-v2'
ARRAYS = {'x','group','fold','time','cause','binary','lab','pair','stratum'}


def stack(data, fields, rows):
    return np.column_stack([data[n][rows] for n in fields.split()])


def write_study(folder, name, x, group, fold, *, time=None, cause=None, binary=None, lab=None, pair=None, stratum=None,
                history=None, donor_columns=0):
    n = len(group)
    arrays = {'x': np.asarray(x,'f4'), 'group': np.asarray(group,'i4'), 'fold': np.asarray(fold,'i1'),
              'time': np.full(n,np.nan,'f4') if time is None else np.asarray(time,'f4'),
              'cause': np.full(n,-1,'i1') if cause is None else np.asarray(cause,'i1'),
              'binary': np.empty((n,0),'i1') if binary is None else np.asarray(binary,'i1').reshape(n,-1),
              'lab': np.empty((n,0),'f4') if lab is None else np.asarray(lab,'f4').reshape(n,-1),
              'pair': np.full(n,-1,'i4') if pair is None else np.asarray(pair,'i4'),
              'stratum': np.zeros(n,'i2') if stratum is None else np.asarray(stratum,'i2')}
    if not n or any(len(a)!=n for a in arrays.values()) or (arrays['group']<0).any() or (arrays['fold']<0).any():
        raise ValueError(f'empty, unaligned or ungrouped derived {name} cohort')
    if history is not None:
        arrays.update(history)
        _validate_history(arrays,n)
    dest = folder/name
    dest.mkdir(exist_ok=True)
    files = {}
    for k,a in arrays.items():
        path = dest/(k+'.npy')
        with path.with_suffix('.tmp').open('wb') as stream:
            np.save(stream,a,allow_pickle=False)
        path.with_suffix('.tmp').replace(path)
        files[k] = file_sha256(path)
    return {'n': n, 'file_hashes': files, 'groups': int(len(np.unique(group))), 'donor_columns':donor_columns,
            'shape': [int(i) for i in arrays['x'].shape], 'fold_sizes': np.bincount(arrays['fold']).tolist()}


def _validate_history(arrays,n):
    offset,days,x = (arrays[k] for k in ('seq_offsets','seq_days','seq_values'))
    if (offset.shape!=(n+1,) or offset.dtype.kind not in 'iu' or offset[0]!=0 or (np.diff(offset)<0).any()
            or offset[-1]!=len(days) or days.ndim!=1 or x.ndim!=2 or len(x)!=len(days)
            or not np.isfinite(days).all() or (days>0).any()):
        raise ValueError('invalid clocked ragged history')


def load_study(folder, name, metadata):
    hashes = metadata['file_hashes']
    if set(hashes) not in (ARRAYS,ARRAYS|HISTORY_ARRAYS):
        raise ValueError('cache arrays or schema mismatch')
    out = {}
    for k in sorted(hashes):
        p = folder/name/(k+'.npy')
        if file_sha256(p)!=hashes[k]:
            raise ValueError(f'derived cache integrity failed for {name}.{k}')
        out[k] = np.load(p,mmap_mode='r',allow_pickle=False)
    if out['x'].shape != tuple(metadata['shape']) or any(len(out[k])!=metadata['n'] for k in ARRAYS):
        raise ValueError('invalid derived array shape')
    if HISTORY_ARRAYS <= out.keys():
        _validate_history(out,metadata['n'])
    return out


def donor_pools(export,k,th,li):
    fields = 'DONOR_ID NON_HRT_DON NUM_KI_TX AGE_DON BMI_DON_CALC GENDER_DON HIST_HYPERTENS_DON HIST_DIABETES_DON'.split()
    def block(f):
        x = np.c_[number(f.AGE_DON,0,110),number(f.BMI_DON_CALC,8,100),_mapped(f.GENDER_DON,{'F':1,'M':0}),
                  _mapped(f.HIST_HYPERTENS_DON,YESNO),_mapped(f.HIST_DIABETES_DON,DONOR_DIABETES_HISTORY)]
        return {'key':numeric_key(f.DONOR_ID),'dcd':f.NON_HRT_DON.eq('Y').to_numpy(),
                'kidney_used':number(f.NUM_KI_TX,0,2),'x':x.astype('f4')}
    rec = project(export,'DECEASED_DONOR_DATA',fields,block)
    non = project(export,'NON_RECOV_OPO_PTS',fields,block)
    if any(len(np.unique(a['key']))!=len(a['key']) or (a['key']==0).any() for a in (rec,non)):
        raise ValueError('donor pools are not keyed uniquely')
    overlap = np.intersect1d(rec['key'],non['key'])
    if len(overlap):
        raise ValueError('recovered and non-recovered source pools overlap')
    dcd = {}
    for table in ('NON_RECOV_DCD_MEASURES','NON_RECOV_INOTROPIC_MEDS'):
        cols = ['DONOR_ID']
        if table=='NON_RECOV_DCD_MEASURES':
            cols += ['SYSTOLIC_PRESSURE','MEAN_PRESSURE','O2_SATURATION']
        data = project(export,table,cols,lambda f:{'key':numeric_key(f.DONOR_ID),
                                                 'has_measure':np.isfinite(number(f[cols[1]],0,300)) if len(cols)>1 else np.ones(len(f),bool)})
        keys = np.unique(data['key'])
        linked = np.isin(data['key'],non['key'])
        dcd[table] = {'forms':len(data['key']),'total_donors':len(keys),'linked':int(np.isin(keys,non['key']).sum()),
                      'linked_reported_measure_donors':int(len(np.unique(data['key'][linked&data['has_measure']])))}
    used = rec['kidney_used']>0
    known = np.isfinite(rec['kidney_used'])
    n = len(used)+len(non['key'])
    audit = {'status':'measured','recovered':len(rec['key']),'non_recovered':len(non['key']),'overlap':len(overlap),
             'dcd_recovered':int(rec['dcd'].sum()),'kidney_use_recorded':int(used.sum()),
             'recovery_kidney_use_unknown':int((~known).sum()),
             'hypothetical_use_lower':float(used.sum()/n),'hypothetical_use_upper':float((used.sum()+(~known).sum()+len(non['key']))/n),
             'kpd_matched_deceased_donors':int(np.isin(rec['key'],k['donor']).sum()),
             'kpd_thoracic_shared_deceased_donors':int(np.sum(np.isin(rec['key'],k['donor'])&np.isin(rec['key'],th['donor']))),
             'kpd_liver_shared_deceased_donors':int(np.sum(np.isin(rec['key'],k['donor'])&np.isin(rec['key'],li['donor']))),
             'non_recovered_ancillary':dcd}
    keys = np.r_[rec['key'],non['key']]
    a = np.r_[np.ones(len(used),'i1'),np.zeros(len(non['key']),'i1')]
    y = np.r_[np.where(known,used,-1),np.full(len(non['key']),-1,'i1')]
    return audit,keys,np.concatenate((rec['x'],non['x'])),np.c_[a,y]


def build_cache(paths, aux, folder, config):
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    definition = {'schema':SCHEMA,'config_sha256':sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
                  'builder_sha256':sha256(''.join(file_sha256(Path(__file__).with_name(k)) for k in
                                                 ('archives.py','cache.py','contracts.py','star_data.py','registry_inputs.py','maths.py')).encode()).hexdigest()}
    mark = folder/'manifest.json'
    with StarExport(paths) as export:
        current = export.inventory(recount=False)
        definition['input_sha256'] = sorted(x['sha256'] for x in current['parts'])
        definition['aux_sha256'] = file_sha256(aux)
        if mark.exists():
            saved = json.loads(mark.read_text(encoding='utf-8'))
            if saved['definition'] == definition:
                return saved
            raise ValueError('existing private cache does not match inputs or builder; choose a fresh work directory')
        if len(current['tables'])!=34 or current['bom_files']!=36 or len(current['absent_dat'])!=31:
            raise ValueError('not the four-part release defined in the study contract')
        forb = {'KIDNEY_FOLLOWUP_DATA.DAT','KIDPAN_FOLLOWUP_DATA.DAT','LIVER_FOLLOWUP_DATA.DAT','DECEASED_DONOR_DCD_MEASURES.DAT'}
        if not forb <= set(current['absent_dat']):
            raise ValueError('release missing-table evidence changed')
        archive_audit = export.inventory(recount=True)
        print(f"v6 archive census: {archive_audit['actual_rows']} data records",flush=True)
        tables, census = zip(*(inception(export,t) for t in KINDS))
        k, th, li, *_ = tables
        pt = np.concatenate([d['pt'] for d in tables])
        donor = np.concatenate([d['donor'] for d in tables])
        g = components(pt,donor)
        strata = np.concatenate([100*i + np.nan_to_num(d['year'],nan=1980).astype(int)//5-390 for i,d in enumerate(tables)])
        good = g>=0
        folds = np.full(len(g),-1,'i1')
        folds[good] = assign_folds(g[good],strata[good],config['seed'],config['folds'])
        bounds = np.cumsum([len(d['pt']) for d in tables])[:-1]
        kg,tg,lg,*_ = np.split(g,bounds)
        kf,tf,lf,*_ = np.split(folds,bounds)
        _, sizes = np.unique(g[good],return_counts=True)
        groups = {'transplant_records_in_graph':int(good.sum()), 'unknown_both_keys':int((~good).sum()),
                  'distinct_components':len(sizes),'largest_component':int(sizes.max()),
                  'fold_sizes': np.bincount(folds[good]).tolist(),
                  'kidney_liver_recipients':len(np.intersect1d(k['pt'][k['pt']>0],li['pt'][li['pt']>0])),
                  'kidney_thoracic_recipients':len(np.intersect1d(k['pt'][k['pt']>0],th['pt'][th['pt']>0])),
                  'liver_simultaneous_kidney':int(li['simultaneous'].sum()),'thoracic_simultaneous_kidney':int(th['simultaneous'].sum())}
        recovery,keys,rx,ry = donor_pools(export,k,th,li)
        valid_donor = np.flatnonzero((donor>0)&good)
        durl,di = np.unique(donor[valid_donor],return_index=True)
        loc = np.searchsorted(durl,keys)
        j = np.minimum(loc,len(durl)-1)
        known = (loc<len(durl))&(durl[j]==keys)
        rg = np.arange(len(keys),dtype='i4')+int(g.max())+1
        rf = np.empty(len(keys),'i1')
        graph = valid_donor[di[j[known]]]
        rg[known],rf[known] = g[graph],folds[graph]
        order = np.random.default_rng(config['seed']).permutation(np.flatnonzero(~known))
        rf[order] = np.arange(len(order))%config['folds']
        del tables,pt,donor,strata,keys,durl,di,valid_donor,loc,j
        deceased = k['don_ty']==0
        audit_ki = deceased & (k['organ']==1)
        twins_for_audit = exact_pairs(k['donor'],k['pt'],audit_ki,audit_ki)
        twins = exact_pairs(k['donor'],k['pt'],deceased & np.isin(k['organ'],[1,2]),audit_ki & (kg>=0))
        pair_codes = np.full(len(kg),-1,'i4')
        pair_codes[twins.ravel()] = np.repeat(np.arange(len(twins)),2)
        ka = kidney_audit(k,twins_for_audit)
        ka['admitted_mate_pairs'] = len(twins)
        cross,ka['crossmatch'] = kidney_crossmatch(export,k)
        donor_extra,ka['deceased_donor_features'] = deceased_donor_inputs(export,k)
        years = np.nan_to_num(k['year'],nan=1980).astype('i2')//5
        kp = np.flatnonzero(np.isin(k['organ'],[1,2]) & (kg>=0) & np.isfinite(k['tx']))
        if not np.isfinite(k['tx'][twins]).all():
            raise ValueError('a mate pair has no transplant clock')
        rows = twins[stratified_sample(years[twins].min(1),config['cpu_pairs'],config['seed'])].ravel()
        studies = {}
        def kid_study(name, i):
            x = np.column_stack([stack(k,'age_donor bmi_donor creat_donor kdpi kdri',i),donor_extra[i],
                                 stack(k,'age female bmi bsa scr cold hla year initial_cpra',i),cross[i],
                                 k['don_ty'][i]==1, k['organ'][i]==2])
            studies[name] = write_study(folder,name,x,kg[i],kf[i],time=k['time'][i],cause=k['cause'][i],binary=k['dgf'][i],
                                        lab=stack(k,'scr6 scr12',i),pair=pair_codes[i],stratum=years[i],
                                        donor_columns=5+donor_extra.shape[1])
        kid_study('kidney_full',kp)
        kid_study('kidney_pilot',rows)
        print(f'v6 kidney cache: {len(kp)} kidney-bearing transplants, {len(rows)//2} pilot pairs',flush=True)
        living,a_living = living_data(export,k,config)
        ix = living['rows']
        def living_study(name, take):
            i = ix[take]
            studies[name] = write_study(folder,name,living['x'][take],kg[i],kf[i],time=k['time'][i],cause=k['cause'][i],
                                        binary=living['htn'][take],lab=np.c_[living['scr'][take],k['scr12'][i]],stratum=years[i],donor_columns=5)
        living_study('living_full',np.arange(len(ix)))
        living_study('living_pilot',stratified_sample(years[ix],config['cpu_living'],config['seed']))
        rp = stratified_sample(ry[:,0],config['cpu_recovery'],config['seed'])
        studies['recovery_full'] = write_study(folder,'recovery_full',rx,rg,rf,binary=ry)
        studies['recovery_pilot'] = write_study(folder,'recovery_pilot',rx[rp],rg[rp],rf[rp],binary=ry[rp])
        del k,living,rx,ry,rg,rf,cross,donor_extra
        l = np.flatnonzero((lg>=0)&np.isfinite(li['tx']))
        ls = np.nan_to_num(li['year'],nan=1980).astype('i2')//5*2+li['simultaneous'].astype('i2')
        for label, take in [('full',l),('pilot',l[stratified_sample(ls[l],config['cpu_liver'],config['seed'])])]:
            lx = np.c_[stack(li,'age_donor bmi_donor creat_donor age female bmi scr year meld cold',take),li['simultaneous'][take]]
            studies['liver_'+label] = write_study(folder,'liver_'+label,lx,lg[take],lf[take],time=li['time'][take],cause=li['cause'][take],stratum=ls[take],donor_columns=3)
        del li
        forms,a_th = thoracic_forms(export,th)
        modalities,a_th['sequence_sources'] = thoracic_inputs(export,th,forms)
        ts = np.nan_to_num(th['year'],nan=1980).astype('i2')//5*4+th['organ']
        for name,(x,phenotype,y) in thoracic_views(th,forms,config).items():
            ok = np.flatnonzero(y['admitted']&(tg>=0))
            a_th[name] = {k:int(y[k]) for k in ('ties','prevalent','delayed_prior_reports')}
            a_th[name]['eligible']=len(ok)
            for label,take in [('full',ok),('pilot',ok[stratified_sample(ts[ok],config['cpu_thoracic'],config['seed'])])]:
                cohort = name+'_'+label
                history = ragged_history(modalities,y['landmark'],take,config['history_cap'])
                a_th[name][label+'_tokens'] = len(history['seq_days'])
                studies[cohort] = write_study(folder,cohort,x[take],tg[take],tf[take],time=y['time'][take],cause=y['cause'][take],
                                              lab=y['lab'][take],stratum=phenotype[take],history=history,donor_columns=3)
        del modalities,history
        ep,x,a,y = cni_next_visit(th,forms,config['cni_duration_cap_days'])
        keep = (tg[ep]>=0)
        if keep.any():
            studies['thoracic_cni'] = write_study(folder,'thoracic_cni',x[keep],tg[ep[keep]],tf[ep[keep]],binary=a[keep],lab=y[keep])
        print(f"v6 thoracic linkage: {a_th['episode_links']} episodes and {a_th['immuno_links']} immuno forms",flush=True)
        out = {'definition':definition,'studies':studies,'recovery':recovery,'audit':{'archives':archive_audit,'groups':groups,
               'inception':dict(zip(KINDS,census)),'kidney':ka,'living':a_living,'thoracic':a_th,'auxiliary':auxiliary_audit(aux)}}
        atomic_json(mark,out)
        return out
