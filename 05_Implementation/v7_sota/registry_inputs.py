from collections import Counter
from contextlib import ExitStack, closing
from hashlib import sha256
import json
import mmap
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from v6_pan_optn.archives import StarExport, private_dir, sha256 as file_hash
from v6_pan_optn.cache import SCHEMA, build_cache, donor_pools, load_study
from v6_pan_optn.contracts import number, stratified_sample
from v8_renal.lanes import FoldLock, unsynced_path
from v6_pan_optn.registry_inputs import DONOR_DIABETES_HISTORY, clock_days
from v6_pan_optn.star_data import (CHUNKS, KINDS, YESNO, _mapped, _tx_block, exact_pairs, inception, living_data,
                                  numeric_key, opaque_key, project, thoracic_forms, thoracic_views)

from .clocks import HISTORY_CHANNELS, clock_gate, fold_lock, merge_history
from .release import FAMILIES, IMPL, ROOT

DONOR = ('age_don','bmi_don','creat_don','female_don','non_hrt_don','hist_hypertens_don','hist_diabetes_don')
RECIPIENT = ('age','female','bmi','bsa','scr','year','hla','dial')
COMPAT = ('cold_hours','cpra','flow_result','ahg_result','donor_recipient_bsa','vad','combined_organ','meld','heart','lung')
AUX_KEYS = {'THORACIC_MCS_DEVICE':'WL_ID_CODE','THORACIC_ADDTL_HLA':'TRR_ID_CODE','THORACIC_IMMUNO_DISCHARGE_DATA':'TRR_ID_CODE'}
HISTORY_WIDTH = len(HISTORY_CHANNELS)
CAUSES = (2,2,2,2,1,0)


BLOCKS = ('donor','recipient','compat')
THORACIC_CORE = ((0,2,1,None,None,None,None), (3,4,5,None,6,7,10,8),
                 (None,None,None,None,None,9,None,None,18,19))
CORE_AXES = {
    'kidney': ((0,1,2,None,5,7,8), (12,13,14,15,16,19,18,None),
               (17,20,None,None,None,None,27,None,None,None)),
    'living': ((0,None,2,1,None,None,None), (5,6,8,7,11,12,10,None),
               (None,None,None,None,9,None,None,None,None,None)),
    'thoracic90': THORACIC_CORE, 'thoracic365': THORACIC_CORE,
    'liver': ((0,1,2,None,None,None,None), (3,4,5,None,6,7,None,None),
              (9,None,None,None,None,None,10,8,None,None)),
    'recovery': ((0,1,None,2,None,3,4), (None,)*len(RECIPIENT), (None,)*len(COMPAT)),
}
CROSSMATCH_RESIDUALS = {'pra_cm':21, 'flow_tested':22, 'ahg_tested':23}
CROSSMATCH_SHARED = {'flow_result':24, 'ahg_result':25}
MCS_COUNT = 'mcs_implants_before_origin'
FAMILY_RESIDUALS = {
    'kidney': {
        'donor': {'WARM_ISCH_TM_DON':6, 'LT_KI_GLOMERUL_COUNT':9, 'RT_KI_GLOMERUL_COUNT':10,
                  'COD_CAD_DON':11, 'don_ty':26},
        'compat': {'KDPI':3, 'KDRI_RAO':4, 'episode_age_don':0, 'episode_bmi_don':1, 'episode_creat_don':2,
                   **dict.fromkeys(CROSSMATCH_RESIDUALS)},
    },
    'living': {'donor': {'egfr_2021_donor':3, 'bsa_don':4}},
    'thoracic90': {'compat': {MCS_COUNT:None}},
    'thoracic365': {'compat': {MCS_COUNT:None}},
    'liver': {},
    'recovery': {},
}
THORACIC_QUARANTINE = {
    'followup_count':11, 'last_followup_scr':12, 'last_followup_bmi':13,
    'last_tacrolimus':14, 'last_cyclosporine':15, 'last_mtor_inhibitor':16,
    'last_belatacept':17, 'last_followup_ef':20, 'last_followup_fev':21,
}
FROZEN_WIDTHS = {'kidney':28, 'living':13, 'thoracic90':22, 'thoracic365':22, 'liver':11, 'recovery':5}


def _columns(x, axes, remap=None):
    if remap is not None:
        axes = [remap.get(i,i) for i in axes]
    cols = [x[:,i] if i is not None else np.full(len(x),np.nan,dtype='f4') for i in axes]
    return np.column_stack(cols).astype('f4',copy=False) if cols else np.empty((len(x),0),dtype='f4')


def harmonize(name,x,*,remap=None):
    if x.ndim!=2 or x.shape[1]!=FROZEN_WIDTHS[name]:
        raise ValueError('comparator input width changed: '+name)
    return tuple(_columns(x,i,remap) for i in CORE_AXES[name])


def _clock_fields(rule,header):
    required = {'event','available','evidence'}
    if not required<=rule.keys() or not rule['evidence'].strip() or rule['event']==rule['available']:
        raise ValueError('clock mapping needs distinct clocks and documented timestamp semantics')
    a = rule['available'].upper()
    event_only = {'IMPLANT_DATE','EXPLANT_DATE','PX_STAT_DATE','PX_STAT_DATE_FOL','TX_DATE'}
    if (a in event_only or a.startswith(('VAL_DT','MEASUREMENT','SERUM_DT'))
            or any(k in a for k in ('QA_DATE','QA_DT','VALIDATION'))):
        raise ValueError('administrative validation and event dates cannot establish result availability')
    if not {rule['event'],rule['available']}<=set(header):
        raise ValueError('documented clock field absent from locked archive')
    return [rule['event'],rule['available']]


def _index(values):
    x = np.asarray(values).copy()
    _,inv,count = np.unique(x,return_inverse=True,return_counts=True)
    valid = np.flatnonzero((x!=b'')&(count[inv]==1))
    return pd.Index(x[valid]),valid


def audit_auxiliary(export,keys,landmarks,rules):
    if not set(rules)<=set(AUX_KEYS):
        raise ValueError('unregistered auxiliary table')
    results, tokens = {},{name:{} for name in landmarks}
    for name,key in AUX_KEYS.items():
        file = name+'.csv'
        header = export.header(file)
        clocks = [c for c in header if re.search(r'DATE|(?:^|_)DT(?:_|$)|TIME|DTTM',c,re.I) and c!=key]
        verified = name in rules
        rule = rules.get(name)
        use = _clock_fields(rule,header) if verified else []
        if verified and (rule['value'] not in header or rule['value']==key or rule['value'].endswith('_ID')):
            raise ValueError('auxiliary payload not an admissible numeric measurement')
        columns = list(dict.fromkeys([key,*clocks,*use,*([rule['value']] if verified else [])]))
        idx, positions = _index(keys[key])
        state = {n:Counter(dict.fromkeys(('admitted','quarantined','missing_clock','clock_reversed','at_or_after_origin',
                                         'unlinked_or_no_origin','missing_value'),0)) for n in landmarks}
        kept = {n:[] for n in landmarks}
        parsed = Counter(dict.fromkeys(clocks,0))
        rows, links = 0,0
        for f in export.frames(file,columns,CHUNKS):
            rows += len(f)
            ji = idx.get_indexer(opaque_key(f[key]))
            linked = ji>=0
            j = np.zeros(len(f),int)
            j[linked] = positions[ji[linked]]
            links += int(linked.sum())
            dates = {k:clock_days(f[k]) for k in set(clocks+use)}
            for k in clocks:
                parsed[k] += int(np.isfinite(dates[k]).sum())
            e,a = (dates[k] for k in use) if verified else (np.full(len(f),np.nan),np.full(len(f),np.nan))
            x = number(f[rule['value']],*rule['range']) if verified else np.full(len(f),np.nan)
            for endpoint,origin in landmarks.items():
                cutoff = np.full(len(f),np.nan)
                cutoff[linked] = origin[j[linked]]
                related = linked & np.isfinite(cutoff)
                timed = related & np.isfinite(e) & np.isfinite(a)
                strict = related & clock_gate(e,a,cutoff)
                admitted = strict & np.isfinite(x)
                state[endpoint].update(admitted=int(admitted.sum()),quarantined=int((~admitted).sum()),
                                       unlinked_or_no_origin=int((~related).sum()),missing_clock=int((related&~timed).sum()),
                                       clock_reversed=int((timed&(e>a)).sum()),at_or_after_origin=int((timed&(e<=a)&(a>=cutoff)).sum()),
                                       missing_value=int((strict&~np.isfinite(x)).sum()))
                if admitted.any():
                    kept[endpoint].append((j[admitted],e[admitted],a[admitted],x[admitted]))
        for endpoint in landmarks:
            blocks = kept[endpoint]
            tokens[endpoint][name] = (tuple(np.concatenate(v) for v in zip(*blocks)) if blocks else
                                      (np.empty(0,int),np.empty(0),np.empty(0),np.empty(0)))
            counts = state[endpoint]
            if counts['quarantined'] + counts['admitted'] != rows or sum(counts[k] for k in
                    ('unlinked_or_no_origin','missing_clock','clock_reversed','at_or_after_origin','missing_value')) != counts['quarantined']:
                raise AssertionError('clock counts do not partition the archive rows')
        results[name] = {'records':rows,'unique_link_rows':links,'header_sha256':sha256('|'.join(header).encode()).hexdigest(),
                         'parseable_candidate_timestamps':dict(parsed),'event_clock_verified':verified,
                         'counts':{n:dict(c) for n,c in state.items()}}
    return results,tokens


def audit_waitlist(export,th,landmarks,rule):
    file = 'THORACIC_WLHISTORY_DATA.csv'
    header = export.header(file)
    key = 'WL_ID_CODE'
    fields = ('CPRA','CURRTHERONDIALYSIS','CURRTHERMECHVENT','CURRTHERDOBUTAMINE')
    clock = _clock_fields(rule,header) if rule is not None else None
    record = rule.get('record_id') if rule is not None else None
    columns = list(dict.fromkeys([key,*fields,'CHG_DATE','CHANGEDATE',*(clock or []),*([record] if record else [])]))
    idx, ep = _index(th['wl'])
    row_count = linked_count = 0
    tally = {k:Counter({'no_link_or_origin':0,'missing_verified_clock':0,'contradictory_clock':0,
                        'outside_pre_origin_prefix':0,'missing_payload':0,'verified_tokens':0,'recorded_prefix_proxy':0})
             for k in landmarks}
    blocks = {k:[] for k in landmarks}
    for f in export.frames(file,columns,CHUNKS):
        row_count += len(f)
        ix = idx.get_indexer(opaque_key(f[key]))
        linked = ix>=0
        linked_count += int(linked.sum())
        j = np.zeros(len(f),int)
        j[linked] = ep[ix[linked]]
        p,q = (clock_days(f[k]) for k in ('CHG_DATE','CHANGEDATE'))
        e,a = (clock_days(f[k]) for k in clock) if clock else (np.full(len(f),np.nan),np.full(len(f),np.nan))
        raw = np.column_stack([number(f[fields[0]],0,100),*[_mapped(f[k],{'Y':1,'N':0,'1':1,'0':0}) for k in fields[1:]]])
        payload = np.isfinite(raw).any(1)
        ident = opaque_key(f[record]) if record else np.full(len(f),b'',dtype='S1')
        for name,origin in landmarks.items():
            related = linked & np.isfinite(origin[j])
            limit = np.minimum(origin[j],th['tx'][j])
            timed = related & np.isfinite(e) & np.isfinite(a)
            ordered = timed & (e<=a)
            allowed = ordered & (e>=th['listed'][j]) & (a<limit)
            keep = allowed & payload
            proxy = related & (p>=th['listed'][j]) & clock_gate(p,q,limit) & payload
            tally[name].update(no_link_or_origin=int((~related).sum()),missing_verified_clock=int((related&~timed).sum()),
                               contradictory_clock=int((timed&~ordered).sum()),outside_pre_origin_prefix=int((ordered&~allowed).sum()),
                               missing_payload=int((allowed&~payload).sum()),verified_tokens=int(keep.sum()),
                               recorded_prefix_proxy=int(proxy.sum()))
            if keep.any():
                blocks[name].append((j[keep],e[keep],a[keep],ident[keep],raw[keep]))
    result = {k:tuple(np.concatenate(v) for v in zip(*b)) for k,b in blocks.items() if b}
    return result,{'records':row_count,'unique_listing_links':linked_count,'verified_clock':clock is not None,
                   'landmarks':{k:dict(v) for k,v in tally.items()}}


def _lock_definition(paths,aux,legacy):
    src = IMPL/'v6_pan_optn'
    builder = ('archives.py','cache.py','contracts.py','star_data.py','registry_inputs.py','maths.py')
    return {'schema':SCHEMA,'config_sha256':sha256(json.dumps(legacy,sort_keys=True).encode()).hexdigest(),
            'builder_sha256':sha256(''.join(file_hash(src/k) for k in builder).encode()).hexdigest(),
            'input_sha256':sorted(file_hash(p) for p in paths),'aux_sha256':file_hash(aux)}


def _align(legacy,group,fold):
    if not np.array_equal(legacy['group'],group) or not np.array_equal(legacy['fold'],fold):
        raise ValueError('source replay disagrees with frozen v6 row-to-component or fold assignment')


def _procurement(export,name):
    header = export.header(name+'.csv')
    fields = ['DONOR_ID','AGE_DON','BMI_DON_CALC','GENDER_DON','NON_HRT_DON','HIST_HYPERTENS_DON','HIST_DIABETES_DON']
    recovered = name=='DECEASED_DONOR_DATA'
    has_bsa = {'HGT_CM_DON_CALC','WGT_KG_DON_CALC'}<=set(header)
    if recovered:
        fields += ['STATUS_DDR']
        if 'CREAT_DON' in header:
            fields += ['CREAT_DON']
    if has_bsa:
        fields += ['HGT_CM_DON_CALC','WGT_KG_DON_CALC']
    def block(f):
        from v6_pan_optn.maths import bsa_m2
        scr = number(f.CREAT_DON,1.e-6,25.) if 'CREAT_DON' in fields else np.full(len(f),np.nan)
        mass = number(f.WGT_KG_DON_CALC,2,350) if has_bsa else np.full(len(f),np.nan,'f4')
        bsa = bsa_m2(number(f.HGT_CM_DON_CALC,30,250),mass).astype('f4') if has_bsa else np.full(len(f),np.nan,'f4')
        return {'key':numeric_key(f.DONOR_ID),'values':np.c_[number(f.AGE_DON,0,110),number(f.BMI_DON_CALC,8,100),scr,
                    _mapped(f.GENDER_DON,{'F':1,'M':0}),_mapped(f.NON_HRT_DON,YESNO),_mapped(f.HIST_HYPERTENS_DON,YESNO),
                    _mapped(f.HIST_DIABETES_DON,DONOR_DIABETES_HISTORY)].astype('f4'),
                'bsa':bsa, 'mass_kg':mass,
                'validated':f.STATUS_DDR.eq('V').to_numpy() if recovered else np.ones(len(f),bool)}
    if not set(fields)<=set(header):
        raise ValueError('donor schema differs from locked field definitions')
    return project(export,name,fields,block)


def _join_procurement(study,name,source,index,key,canonical):
    pos = index.get_indexer(key)
    linked = np.flatnonzero(pos>=0)
    ok = linked[source['validated'][pos[linked]]]
    static = study['donor']
    values = np.full_like(static,np.nan)
    values[ok] = source['values'][pos[ok]]
    extra = [i for i,v in enumerate(CORE_AXES[name][0]) if v is None]
    static[:,extra] = values[:,extra]
    if 'bsa' in source:
        donor_bsa = np.full(len(static),np.nan,'f4')
        donor_bsa[ok] = source['bsa'][pos[ok]]
        rec_bsa = study['recipient'][:,RECIPIENT.index('bsa')]
        bsa_col = COMPAT.index('donor_recipient_bsa')
        if CORE_AXES[name][2][bsa_col] is None:
            valid = (donor_bsa>0)&(rec_bsa>0)&np.isfinite(donor_bsa)&np.isfinite(rec_bsa)
            study['compat'][:,bsa_col] = np.where(valid,donor_bsa/rec_bsa,np.nan).astype('f4')
    if name=='kidney':
        mass = np.full(len(static),np.nan,'f4')
        if 'mass_kg' in source:
            mass[ok] = source['mass_kg'][pos[ok]]
        study['donor_mass_kg'] = mass
        if not np.array_equal(static[canonical,4:],values[canonical,4:],equal_nan=True):
            raise AssertionError('validated donor history conflicts with frozen kidney features')
        # Use the same donor record for every deceased episode, whether or not its mate appears in the cohort.
        static[canonical] = values[canonical]


def crossmatch_admission(export,kidney,rule,sensitivity):
    idx = pd.Index(kidney['uid'])
    strict = np.zeros(len(idx),bool)
    specimen = np.zeros_like(strict)
    if rule is None and not sensitivity:
        return strict,specimen,{'status':'not requested'}
    if not idx.is_unique or (idx==b'').any():
        raise ValueError('kidney/pancreas episode keys must be unique and nonempty')
    table = 'KIDPAN_PRA_CROSSMATCH_DATA.csv'
    serum = 'SERUM_DT_RECENT'
    header = export.header(table)
    clocks = _clock_fields(rule,header) if rule is not None else [serum]
    if clocks[0]!=serum:
        raise ValueError('crossmatch event clock must be the specimen clock of the locked measurements')
    identity = {'PT_CODE':'pt','WL_ID_CODE':'wl','ORGAN':'organ'}
    extra = [k for k in identity if k in header]
    if any(identity[k] not in kidney for k in extra):
        raise ValueError('assay identity fields do not have an authoritative episode crosswalk')
    found = np.zeros_like(strict)
    pre_tx,unverified = 0,0
    for frame in export.frames(table,['TRR_ID_CODE',*clocks,*extra],CHUNKS):
        j = idx.get_indexer(opaque_key(frame.TRR_ID_CODE))
        if (j<0).any() or len(np.unique(j))!=len(j) or found[j].any():
            raise ValueError('crossmatch clock failed the frozen unique episode join')
        found[j] = True
        verified = (kidney['pt'][j]>0)&np.isin(kidney['organ'][j],[1,2,3])
        if 'PT_CODE' in extra:
            verified &= numeric_key(frame.PT_CODE)==kidney['pt'][j]
        if 'WL_ID_CODE' in extra:
            listing = opaque_key(frame.WL_ID_CODE)
            verified &= (listing!=b'')&(listing==kidney['wl'][j])
        if 'ORGAN' in extra:
            verified &= _mapped(frame.ORGAN,{'KI':1,'KP':2,'PA':3},0)==kidney['organ'][j]
        e,t = clock_days(frame[serum]),kidney['tx'][j]
        dated = np.isfinite(e)&np.isfinite(t)&(e<=t)
        pre_tx += int(dated.sum())
        unverified += int((~verified).sum())
        specimen[j] = dated&verified
        if rule is not None:
            strict[j] = verified&clock_gate(e,clock_days(frame[clocks[1]]),t)
    if np.any(strict&~specimen):
        raise AssertionError('verified crossmatch readiness cannot precede a post-origin specimen')
    n = int(found.sum())
    return strict,specimen,{'status':'audited','records':n,'pre_tx_specimen':pre_tx,
                            'quarantined_by_specimen':n-pre_tx,'strictly_available':int(strict.sum()),
                            'identity':'unique locked TRR episode plus direct identity fields when present',
                            'direct_identity_columns':extra,'unverified_identity':unverified,
                            'verified_identity_pre_tx_specimen':int(specimen.sum())}


def implant_clock_counts(export,listing_keys,landmarks):
    idx,positions = _index(listing_keys)
    counts = {name:np.zeros(len(listing_keys),dtype='i4') for name in landmarks}
    linked = Counter()
    rows,links,parsed = 0,0,0
    for frame in export.frames('THORACIC_MCS_DEVICE.csv',['WL_ID_CODE','IMPLANT_DATE'],CHUNKS):
        rows += len(frame)
        hit = idx.get_indexer(opaque_key(frame.WL_ID_CODE))
        use = hit>=0
        j = positions[hit[use]]
        date = clock_days(frame.IMPLANT_DATE)
        parsed += int(np.isfinite(date).sum())
        links += len(j)
        for name,origin in landmarks.items():
            t = origin[j]
            related = np.isfinite(t)
            linked[name] += int(related.sum())
            early = related & np.isfinite(date[use]) & (date[use]<t)
            np.add.at(counts[name],j[early],1)
    values = {name:np.where(x>0,x,np.nan).astype('f4') for name,x in counts.items()}
    audit = {'rule':'IMPLANT_DATE < t0; event-date sensitivity only', 'records':rows, 'unique_link_rows':links,
             'parseable_implant_dates':parsed, 'counts':{name:{'matched_eligible_rows':int(np.isfinite(landmarks[name]).sum()),
                 'linked_records':linked[name],'admitted_records':int(x.sum()),'quarantined_records':rows-int(x.sum()),
                 'prediction_rows_with_payload':int((x>0).sum())} for name,x in counts.items()}}
    return values,audit


def _crossmatch_features(study,admitted):
    overrides = {k:study[k].copy() for k in ('compat','residual_compat')}
    for output,axis in CROSSMATCH_SHARED.items():
        overrides['compat'][admitted,COMPAT.index(output)] = study['x'][admitted,axis]
    names = tuple(FAMILY_RESIDUALS['kidney']['compat'])
    for output,axis in CROSSMATCH_RESIDUALS.items():
        overrides['residual_compat'][admitted,names.index(output)] = study['x'][admitted,axis]
    return overrides


def _make_study(name,base,*,v6_cache=False):
    x = base['x']
    # The frozen v6 cache stores warm ischemia after the two history fields.
    remap = {6:8, 7:6, 8:7} if v6_cache and name=='kidney' else None
    core = harmonize(name,x,remap=remap)
    maps = FAMILY_RESIDUALS[name]
    residual = {f'residual_{k}':_columns(x,maps.get(k,{}).values(),remap) for k in BLOCKS}
    blocked = (set(CROSSMATCH_RESIDUALS.values())|set(CROSSMATCH_SHARED.values()) if name=='kidney' else
               set(THORACIC_QUARANTINE.values()) if name.startswith('thoracic') else set())
    represented = {i for values in CORE_AXES[name] for i in values if i is not None}
    represented |= {i for mapping in maps.values() for i in mapping.values() if i is not None}
    if represented & blocked or represented | blocked != set(range(x.shape[1])):
        raise AssertionError('unaccounted comparator axis: '+name)
    return {**base,**dict(zip(BLOCKS,core)),**residual}


def admitted_blocks(family,study,*,physiology=False,nephron=False):
    result = {k:study[k] for k in (*BLOCKS,*('residual_'+b for b in BLOCKS))}
    if family=='recovery':
        result['donor'] = result['donor'][:,np.arange(len(DONOR))!=DONOR.index('non_hrt_don')]
    elif physiology:
        from v6_pan_optn.maths import egfr_2021

        d,r,c = (result[k] for k in BLOCKS)
        age,bmi,scr,sex,dcd = d.T[:5]
        ra,rs,rb,r_bsa,creat,yr,hla,dial = r.T
        cold,cpra,_,_,bsa,vad,_,meld,*_ = c.T
        sex_known = np.isfinite(sex) & np.isin(sex,[0,1])
        # A verified donor sex is required; an unknown-sex adult gets no sex-averaged eGFR signal.
        eg_d = np.where((age>=18)&sex_known&(scr>0)&np.isfinite(scr),egfr_2021(scr,age,sex),np.nan)
        rs_known = np.isfinite(rs) & np.isin(rs,[0,1])
        eg_r = np.where((ra>=18)&rs_known&(creat>0)&np.isfinite(creat),egfr_2021(creat,ra,rs),np.nan)

        def ratio(a,b):
            valid = (a>0)&(b>0)&np.isfinite(a)&np.isfinite(b)
            return np.log(np.where(valid,a,1.))-np.log(np.where(valid,b,1.))+np.where(valid,0.,np.nan)

        log_scr_d = np.where((scr>0)&np.isfinite(scr),np.log1p(scr),np.nan)
        log_scr_r = np.where((creat>0)&np.isfinite(creat),np.log1p(creat),np.nan)
        log_cold = np.where((cold>=0)&np.isfinite(cold),np.log1p(cold),np.nan)
        era_recent = np.where(np.isfinite(yr),np.maximum(0.,yr-2014.)/10.,np.nan)
        bsa_ok = (bsa>0)&np.isfinite(bsa)
        dcd_ok = np.isfinite(dcd)&np.isin(dcd,[0,1])
        cold_dcd = np.where((cold>=0)&np.isfinite(cold)&dcd_ok,cold,np.nan)*np.where(dcd_ok,dcd,np.nan)
        hla_ok = (hla>=0)&np.isfinite(hla)&(cpra>=0)&np.isfinite(cpra)
        # Reserve proxy: donor eGFR with donor-to-recipient body-size mismatch, not a nephron-count estimate.
        eg_reserve = np.where((eg_d>0)&np.isfinite(eg_d)&bsa_ok,np.log(eg_d)+np.log(bsa),np.nan)
        bsa_age = np.where(bsa_ok&(age>0)&np.isfinite(age),np.log(bsa)*np.log(age/40.),np.nan)
        extra_d = (log_scr_d,eg_d)
        extra_r = (eg_r,eg_r*dial,log_scr_r,era_recent)
        extra_c = (log_cold,ratio(bmi,rb),eg_reserve,ratio(age,ra),ratio(bsa,np.ones(len(bsa))),cold_dcd,
                   bsa_age,np.where(hla_ok,hla*cpra/100.,np.nan),eg_r*vad,eg_r*meld)
        result['residual_donor'] = np.column_stack((result['residual_donor'],*extra_d)).astype('f4')
        result['residual_recipient'] = np.column_stack((result['residual_recipient'],*extra_r)).astype('f4')
        result['residual_compat'] = np.column_stack((result['residual_compat'],*extra_c)).astype('f4')
        if nephron and family=='kidney':
            mass = study.get('donor_mass_kg',np.full(len(d),np.nan))
            idx = tuple(FAMILY_RESIDUALS['kidney']['donor'])
            warm, gl, gr = (study['residual_donor'][:,idx.index(k)] for k in
                            ('WARM_ISCH_TM_DON','LT_KI_GLOMERUL_COUNT','RT_KI_GLOMERUL_COUNT'))
            adult_d = np.isfinite(age)&(age>=18.)
            valid_gl = np.isfinite(gl)&np.isfinite(gr)&(gl>=0.)&(gr>=0.)
            burden = np.where(valid_gl,gl+gr,np.nan)
            mass_ok = np.isfinite(mass)&(mass>0.)
            endowment = np.where(adult_d&mass_ok,np.log(np.where(mass_ok,mass,1.))-np.log1p(burden),np.nan)
            warm_h = np.where(np.isfinite(warm)&(warm>=0.)&adult_d,warm/60.,np.nan)
            ischemia = np.log1p(warm_h)+np.where(dcd_ok,dcd*log_cold,np.nan)
            bsa_r_ok = np.isfinite(r_bsa)&(r_bsa>0.)
            rcr = np.where((ra>=18.)&(dial==0)&bsa_r_ok,endowment-np.log(np.where(bsa_r_ok,r_bsa,1.)),np.nan)
            result['residual_donor'] = np.column_stack((result['residual_donor'],endowment)).astype('f4')
            result['residual_compat'] = np.column_stack((result['residual_compat'],ischemia,burden*ischemia,rcr)).astype('f4')
    return result


def feature_view(raw,proper,view):
    from v6_pan_optn.experiments import Scale

    missing = ~np.isfinite(raw)
    if view=='masks':
        return missing.astype('f4')
    z = Scale.fit(raw[proper]).transform(raw)
    if view=='values':
        return z[:,:raw.shape[1]]
    if view!='combined':
        raise ValueError('unknown feature view')
    return z


class _GuardedExport(StarExport):
    def __init__(self,paths,guard,*,staged=False):
        super().__init__(paths)
        self.guard = guard
        self.staged = staged

    def frames(self,name,columns,chunksize):
        if self.staged:
            chunksize = min(chunksize,4096)
        with closing(super().frames(name,columns,chunksize)) as frames:
            if self.staged:
                self.guard(force=True)
            for frame in frames:
                if self.staged:
                    self.guard(force=True)
                elif self.guard is not None:
                    self.guard()
                yield frame
                if self.staged:
                    del frame
                    self.guard(force=True)


def audit_and_lock(paths, aux, work, existing, legacy, *, pin_manifest=False):
    """Memory-bounded admission: cache identity, manifest and the frozen study lock only.

    Returns a typed admission object; no follow-up view, history lane or CNI frame is loaded.
    """
    if existing is None:
        if pin_manifest:
            raise ValueError('staged admission requires an existing frozen v6 cache')
        cache_path = private_dir(Path(work)/'v6-input-lock', ROOT)
        manifest = build_cache(paths, aux, cache_path, legacy)
    else:
        cache_path = unsynced_path(existing, ROOT, must_exist=True)
        path = unsynced_path(cache_path/'manifest.json', ROOT, must_exist=True)
        if pin_manifest:
            raw = path.read_bytes()
            manifest = json.loads(raw.decode('utf-8'))
        else:
            manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest['definition'] != _lock_definition(paths, aux, legacy):
        raise ValueError('read-only v6 cache does not match the approved archives, executable or protocol')
    admission = {'cache_path': cache_path, 'manifest': manifest}
    if pin_manifest:
        admission['manifest_sha256'] = sha256(raw).hexdigest()
    return admission


def open_fold_views(lock, stage, scope, *, full=False, guard=None):
    """Map only the views a stage needs; an unknown stage/scope pair fails closed."""
    if stage not in {'audit', 'fit', 'score', 'renal-eval', 'publish'}:
        raise ValueError('unknown fold-view stage: '+repr(stage))
    if scope not in {'renal_only', 'aux_ablation', 'clock_sensitivity'}:
        raise ValueError('unknown fold-view scope: '+repr(scope))
    return {'stage': stage, 'scope': scope, 'full': bool(full), 'admission': lock}


def _stratum(year, index):
    return 100*index+np.nan_to_num(year,nan=1980).astype(int)//5-390


def _disk_edge_tables(export, directory, stack):
    """Write only the three canonical edge/stratum vectors, in frozen CSV order."""
    for i,name in enumerate(KINDS):
        fields = ('recipient','donor','stratum')
        files = [directory/f'{i}-{field}.i64' for field in fields]
        rows = 0
        with ExitStack() as writers:
            outputs = [writers.enter_context(path.open('xb')) for path in files]
            for frame in export.frames(name+'.csv',['PT_CODE','DONOR_ID','TX_DATE','DATA_TRANSPLANT'],CHUNKS):
                block = _tx_block(frame)
                for out,values in zip(outputs,(block['pt'],block['donor'],_stratum(block['year'],i))):
                    out.write(np.ascontiguousarray(values,dtype='<i8'))
                rows += len(block['pt'])
        mapped = {}
        for field,path in zip(fields,files):
            if rows:
                stream = stack.enter_context(path.open('rb'))
                raw = stack.enter_context(mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ))
                mapped[field] = np.ndarray((rows,),dtype='<i8',buffer=raw)
            else:
                mapped[field] = np.empty(0,dtype='<i8')
        yield {'name':name,**mapped}


def _recovery_replay(export,tables,tickets,legacy,rec,full):
    non = _procurement(export,'NON_RECOV_OPO_PTS')
    first_three = (tables[name] for name in KINDS[:3])
    recovery,keys,_,labels = donor_pools(export,*first_three)
    del _
    if not np.array_equal(keys,np.r_[rec['key'],non['key']]):
        raise ValueError('recovery ordering deviates from donor linkage lock')
    donors = np.concatenate([tables[name]['donor'] for name in KINDS])
    graph = np.concatenate([tickets[name][0] for name in KINDS])
    folds = np.concatenate([tickets[name][1] for name in KINDS])
    valid = np.flatnonzero((donors>0)&(graph>=0))
    dk,loc = np.unique(donors[valid],return_index=True)
    pos = pd.Index(dk).get_indexer(keys)
    rg = np.arange(len(keys),dtype='i4')+int(graph.max())+1
    rf = np.empty(len(keys),'i1')
    known = pos>=0
    link = valid[loc[pos[known]]]
    rg[known],rf[known] = graph[link],folds[link]
    order = np.random.default_rng(legacy['seed']).permutation(np.flatnonzero(~known))
    rf[order] = np.arange(len(order))%legacy['folds']
    rp = np.arange(len(keys)) if full else stratified_sample(labels[:,0],legacy['cpu_recovery'],legacy['seed'])
    missingness = {label:{key:int((~np.isfinite(src['values'][:,j])).sum()) for j,key in enumerate(DONOR)}
                   for label,src in (('recovered_source',rec),('nonrecovered_source',non))}
    return (rg[rp],rf[rp]),labels[rp],np.where(rp<len(rec['key']),0,-1).astype('i1'),recovery,missingness


def _admit_inception(name,study,raw,rows,time,procurement,index):
    if not np.array_equal(study['time'],time[rows],equal_nan=True):
        raise ValueError('locked thoracic target mismatch' if name.startswith('thoracic') else
                         'locked inception target mismatch')
    dt = raw['don_ty'][rows]
    study['donor_status'] = np.where(np.isin(dt,[0,1]),dt,-1).astype('i1')
    if CORE_AXES[name][1][RECIPIENT.index('bsa')] is None:
        study['recipient'][:,RECIPIENT.index('bsa')] = raw['bsa'][rows]
    if name=='living':
        study['donor'][:,DONOR.index('bmi_don')] = raw['bmi_donor'][rows]
    else:
        deceased = np.where(dt==0,raw['donor'][rows],-1)
        _join_procurement(study,name,procurement,index,deceased,dt==0)


def write_registry_shards(paths, aux, work, existing, legacy, cfg, *, guard, full=True):
    """Verify the global graph before emitting registered full or pilot study shards."""
    if not callable(guard) or existing is None:
        raise ValueError('staged admission requires an active guard and an existing frozen v6 cache')
    guard(force=True)
    if cfg['registry']['history_cap'] != 32:
        raise ValueError('staged admission requires the registered 32-token history cap')
    paths = tuple(unsynced_path(path,ROOT,must_exist=True) for path in paths)
    aux = unsynced_path(aux,ROOT,must_exist=True)
    work = unsynced_path(work,ROOT,must_exist=True)
    existing = unsynced_path(existing,ROOT,must_exist=True)
    if len(paths)!=4 or len(set(paths))!=4 or not all(p.is_file() for p in (*paths,aux)):
        raise ValueError('staged admission requires four distinct STAR archives and the auxiliary package')
    if not work.is_dir() or not existing.is_dir():
        raise ValueError('staged admission requires private work and frozen cache directories')
    if work.is_relative_to(existing) or existing.is_relative_to(work):
        raise ValueError('staged work and frozen v6 cache must be disjoint')
    from .registry_shards import write_study_shard

    _,audit,source = _open_registry(paths,aux,work,existing,legacy,cfg,full,guard=guard,sink=write_study_shard)
    return audit,source


def open_registry(paths,aux,work,existing,legacy,cfg,full,*,admission_only=False,guard=None):
    return _open_registry(paths,aux,work,existing,legacy,cfg,full,admission_only=admission_only,guard=guard)


def _open_registry(paths,aux,work,existing,legacy,cfg,full,*,admission_only=False,guard=None,sink=None):
    from .causal import cni_measured_missing, cni_sources, primary_cni_inputs

    staged = sink is not None
    def check():
        if guard is not None:
            guard(force=True)

    check()
    admission = audit_and_lock(paths,aux,work,existing,legacy,pin_manifest=True) if staged else audit_and_lock(
        paths,aux,work,existing,legacy)
    cache_path,manifest = admission['cache_path'],admission['manifest']
    check()
    tag = '_full' if full else '_pilot'
    def verified_study(name):
        if staged:
            check()
        metadata = manifest['studies'][name]
        for field in metadata['file_hashes']:
            if not re.fullmatch(r'[a-z_]+',field):
                raise ValueError('invalid locked cache field')
            unsynced_path(cache_path/name/(field+'.npy'),ROOT,must_exist=True)
        out = load_study(cache_path,name,metadata)
        if staged:
            check()
        return out

    def make(name):
        return _make_study(name,verified_study(name+tag),v6_cache=True)

    studies = {} if staged else {name:make(name) for name in FAMILIES}
    legacy_study_lock = None if staged else fold_lock(studies,legacy['folds'])
    secondary = 'thoracic_cni' in manifest['studies']
    if secondary and not staged:
        studies['cni_secondary'] = verified_study('thoracic_cni')
    opts = cfg['registry']
    sensitivity = opts['clinical_clock_sensitivity']
    frozen_tickets,replay_tickets,ancillary_tickets = {},{},{}
    def claim(name,group,fold):
        s = make(name) if staged else studies[name]
        _align(s,group,fold)
        if staged:
            check()
            frozen_tickets[name] = {k:s[k] for k in ('group','fold')}
            replay_tickets[name] = {'group':group,'fold':fold}
        return s

    def emit(lane,name,s):
        if staged:
            check()
            sink(work,lane,name,s)
            check()

    def strict_family(name,s):
        if staged:
            emit('strict',name,{k:v for k,v in s.items() if k not in ('seq_offsets','seq_days','seq_values','clock_sensitivity')})

    def ancillary(lane,name,s):
        if s is not None:
            if staged:
                ancillary_tickets[name] = {k:s[k] for k in ('group','fold')}
                emit(lane,name,s)
            else:
                studies[name] = s

    if staged:
        check()
    with _GuardedExport(paths,guard,staged=staged) as export:
        if sorted(p['sha256'] for p in export.parts) != manifest['definition']['input_sha256']:
            raise ValueError('input changed after manifest verification')
        if staged:
            from v8_renal.worker_contract import streaming_lock

            with TemporaryDirectory(dir=work,prefix='.audit-lock-') as directory, ExitStack() as stack:
                directory = Path(directory)
                tables = list(_disk_edge_tables(export,directory,stack))
                check()
                global_lock,tickets = streaming_lock(tables,legacy['seed'],legacy['folds'],work=directory)
                check()
                rec = _procurement(export,'DECEASED_DONOR_DATA')
                edges = {t['name']:{'donor':t['donor']} for t in tables}
                recovery_replay = _recovery_replay(export,edges,tickets,legacy,rec,full)
                del tables,edges
        else:
            tables = {name:inception(export,name)[0] for name in KINDS}
            k,th,li = (tables[n] for n in KINDS[:3])
            edges = {name:(row['pt'],row['donor']) for name,row in tables.items()}
            strata = {name:_stratum(row['year'],i) for i,(name,row) in enumerate(tables.items())}
            global_lock,tickets = FoldLock.from_edges(edges,strata,legacy['seed'],legacy['folds'])
            rec = _procurement(export,'DECEASED_DONOR_DATA')
            recovery_replay = _recovery_replay(export,tables,tickets,legacy,rec,full)
            del tables,edges,strata
        (kg,kf),(tg,tf),(lg,lf) = (tickets[n] for n in KINDS[:3])
        del tickets
        di = pd.Index(rec['key'])
        if not di.is_unique:
            raise ValueError('validated procurement records are not donor-unique')
        recovery_ticket,labels,donor_status,recovery,recovery_missingness = recovery_replay
        rs = claim('recovery',*recovery_ticket)
        if not np.array_equal(rs['binary'],labels):
            raise ValueError('locked recovery endpoint mismatch')
        rs['donor_status'] = donor_status
        strict_family('recovery',rs)
        del rs,recovery_replay,labels,donor_status,recovery_ticket
        if staged:
            k = inception(export,KINDS[0])[0]
        if full:
            kidney = np.flatnonzero(np.isin(k['organ'],[1,2])&(kg>=0)&np.isfinite(k['tx']))
        else:
            year = np.nan_to_num(k['year'],nan=1980).astype('i2')//5
            ds = k['don_ty']==0
            twins = exact_pairs(k['donor'],k['pt'],ds&np.isin(k['organ'],[1,2]),ds&(k['organ']==1)&(kg>=0))
            kidney = twins[stratified_sample(year[twins].min(1),legacy['cpu_pairs'],legacy['seed'])].ravel()
            del ds,twins
        km = claim('kidney',kg[kidney],kf[kidney])
        _admit_inception('kidney',km,k,kidney,k['time'],rec,di)
        strict,specimen,assay_audit = crossmatch_admission(export,k,opts['verified_crossmatch_clock'],sensitivity)
        rare = strict[kidney]
        verified_crossmatch_rows_used = int(rare.sum())
        if rare.any():
            km.update(_crossmatch_features(km,rare))
        strict_family('kidney',km)
        if sensitivity:
            relaxed = specimen[kidney]
            payload = np.isfinite(km['x'][:,21:26]).any(1)
            proxy_features = _crossmatch_features(km,relaxed)
            if staged:
                emit('date-proxy','kidney',proxy_features)
            else:
                km['clock_sensitivity'] = proxy_features
            assay_audit.update(rule='SERUM_DT_RECENT <= TX_DATE; specimen-date sensitivity only',
                               locked_eligible_rows=len(kidney), matched_pre_tx_specimens=int(relaxed.sum()),
                               prediction_rows_with_payload=int((relaxed&payload).sum()),
                               comparator_payload_quarantined=int((payload&~relaxed).sum()),
                               additional_prediction_rows_with_payload=int((relaxed&payload&~rare).sum()))
            del relaxed,payload,proxy_features
        del km,strict,specimen,rare,kidney
        living = living_data(export,k,legacy)[0]['rows']
        if not full:
            living = living[stratified_sample(year[living],legacy['cpu_living'],legacy['seed'])]
            del year
        ls = claim('living',kg[living],kf[living])
        _admit_inception('living',ls,k,living,k['time'],rec,di)
        strict_family('living',ls)
        del ls,k,kg,kf,living
        if staged:
            li = inception(export,KINDS[2])[0]
        li_rows = np.flatnonzero((lg>=0)&np.isfinite(li['tx']))
        if not full:
            lstrata = np.nan_to_num(li['year'],nan=1980).astype('i2')//5*2+li['simultaneous'].astype('i2')
            li_rows = li_rows[stratified_sample(lstrata[li_rows],legacy['cpu_liver'],legacy['seed'])]
        ls = claim('liver',lg[li_rows],lf[li_rows])
        _admit_inception('liver',ls,li,li_rows,li['time'],rec,di)
        strict_family('liver',ls)
        del ls,li,lg,lf,li_rows
        if staged:
            th = inception(export,KINDS[1])[0]
        forms,_ = thoracic_forms(export,th)
        if staged:
            check()
        views = {name:targets for name,(_,_,targets) in thoracic_views(th,forms,legacy).items()}
        if staged:
            check()
        ts = np.nan_to_num(th['year'],nan=1980).astype('i2')//5*4+th['organ']
        selected,rows = {},{}
        for name,targets in views.items():
            use = np.flatnonzero(targets['admitted']&(tg>=0))
            take = use if full else use[stratified_sample(ts[use],legacy['cpu_thoracic'],legacy['seed'])]
            cutoff = np.full(len(tg),np.nan)
            cutoff[take] = targets['landmark'][take]
            selected[name],rows[name] = cutoff,take
        audit,tokens = audit_auxiliary(export,{'WL_ID_CODE':th['wl'],'TRR_ID_CODE':th['uid']},selected,opts['aux_clock_rules'])
        listing,waitlist_audit = audit_waitlist(export,th,selected,opts.get('waitlist_clock'))
        history_audit = {}
        if sensitivity:
            counts,mcs_audit = implant_clock_counts(export,th['wl'],selected)
        for name,landmark in selected.items():
            ix = rows[name]
            s = claim(name,tg[ix],tf[ix])
            _admit_inception(name,s,th,ix,views[name]['time'],rec,di)
            aux_tokens = {k:(i,e,a,np.full(len(i),b'',dtype='S1'),v[:,None])
                          for k,(i,e,a,v) in zip(('mcs','hla','discharge'),tokens.pop(name).values())}
            strict_tokens = dict(aux_tokens)
            if name in listing:
                strict_tokens['listing'] = listing.pop(name)
            decay = cfg.get('renal_4d',{}).get('trough_decay_days')
            strict_history,strict_count = merge_history(s,strict_tokens,landmark,ix,opts['history_cap'],lane='strict',
                                                       trough_decay_days=decay)
            s['history_lanes'] = {'strict':strict_history}
            strict_family(name,s)
            if staged:
                del s['history_lanes']
            del strict_history,strict_tokens
            recorded,recorded_count = merge_history(s,aux_tokens,landmark,ix,opts['history_cap'],lane='recorded',
                                                     trough_decay_days=decay)
            history_audit[name] = {'strict':strict_count,'recorded':recorded_count}
            if not staged:
                s['history_lanes']['recorded'] = recorded
            if sensitivity:
                values = counts.pop(name)
                x = s['residual_compat'].copy()
                x[:,tuple(FAMILY_RESIDUALS[name]['compat']).index(MCS_COUNT)] = values[ix]
                if staged:
                    emit('date-proxy',name,{'residual_compat':x,'history_lanes':{'recorded':recorded}})
                else:
                    s['clock_sensitivity'] = {'residual_compat':x}
                del x,values
            del s,recorded,aux_tokens
        del tokens,listing,rec,di,views,selected,rows
        forms['measured_missing'] = cni_measured_missing(export,th,forms)
        sources = cni_sources(export,th,opts)
        primary,primary_audit = primary_cni_inputs(export,th,forms,tg,tf,opts,admission_only=admission_only,sources=sources)
        ancillary('cni','cni_primary',primary)
        del primary
        proxy,proxy_audit = primary_cni_inputs(export,th,forms,tg,tf,opts,visit_proxy=True,
                                               admission_only=admission_only or not sensitivity,sources=sources)
        ancillary('cni-proxy','cni_proxy',proxy)
        del proxy,sources,forms,th,tg,tf
        if secondary:
            ancillary('cni','cni_secondary',verified_study('thoracic_cni') if staged else studies['cni_secondary'])
    study_lock = fold_lock(frozen_tickets,legacy['folds']) if staged else legacy_study_lock
    by_family = replay_tickets if staged else {name:studies[name] for name in FAMILIES}
    global_lock = global_lock.bind(by_family,legacy['folds'])
    if global_lock.family_fold_sha256 != study_lock:
        raise AssertionError('global replay did not preserve every frozen family ticket')
    complete_lock = fold_lock({**frozen_tickets,**ancillary_tickets} if staged else studies,legacy['folds'])
    manifest_path = cache_path/'manifest.json'
    if staged:
        manifest_path = unsynced_path(manifest_path,ROOT,must_exist=True)
    manifest_sha256 = file_hash(manifest_path)
    if staged and manifest_sha256 != admission['manifest_sha256']:
        raise ValueError('frozen v6 manifest changed during replay')
    identity = {'v6_manifest_sha256':manifest_sha256,'locked_family_folds_sha256':study_lock,
                'global_graph_sha256':global_lock.global_graph_sha256,
                'all_endpoint_folds_sha256':complete_lock,'archive_sha256':manifest['definition']['input_sha256']}
    audit = {'auxiliary_clocks':audit,'verified_crossmatch_rows_used':verified_crossmatch_rows_used,'cni_admission':primary_audit,
             'history_merge':history_audit,'waitlist_history':waitlist_audit,
             'thoracic_followup_strict':{'status':'blocked','excluded_comparator_axes':THORACIC_QUARANTINE,
                 'reason':'no separately verified clinical availability; frozen follow-up clocks still define matched outcomes and origins'},
             'recovery_use_bounds':[recovery['hypothetical_use_lower'],recovery['hypothetical_use_upper']]}
    if sensitivity:
        audit['clinical_clock_sensitivity'] = {'claim':'timestamp sensitivity, not verified clinical access',
                                               'KIDPAN_PRA_CROSSMATCH_DATA':assay_audit,'THORACIC_MCS_DEVICE':mcs_audit}
    audit['prefit'] = {'status':'completed','cni':{'measured_date':primary_audit,'recorded_visit_date':proxy_audit},
                       'history':{'listing':waitlist_audit,'merge':history_audit},'recovery_missingness':recovery_missingness,
                       'donor_controls':{'measured_date':primary_audit['donor_controls'],
                                         'recorded_visit_date':proxy_audit['donor_controls']}}
    if guard is not None:
        guard(force=True)
    return None if admission_only else studies,audit,identity
