import numpy as np
import pandas as pd

from .contracts import availability, dates, drug_state, kdpi, kidney_cause, number
from .maths import bsa_m2, egfr_2021


CHUNKS = 25_000
KINDS = ('KIDPAN_DATA', 'THORACIC_DATA', 'LIVER_DATA', 'INTESTINE_DATA', 'VCA_DATA', 'VCA_DATA_NEW')
BASE = 'PT_CODE DONOR_ID TRR_ID_CODE TX_DATE DATA_TRANSPLANT'.split()
COMMON = 'AGE GENDER BMI_CALC HGT_CM_CALC WGT_KG_CALC AGE_DON BMI_DON_CALC CREAT_DON DON_TY'.split()
KIDNEY = 'ORGAN KDPI KDRI_RAO HLAMIS COLD_ISCH_KI CREAT_TRR GTIME_KI GSTATUS_KI DWFG_KI FIRST_WK_DIAL CREAT6M CREAT1Y INIT_CPRA INIT_DATE STATUS_TRR VAL_DT_TRR'.split()
THORACIC = 'ORGAN CREAT_TRR GTIME GSTATUS PTIME PSTATUS VAD_DEVICE_TY_TRR DIAL_PRIOR_TX TXKID WL_ID_CODE INIT_DATE HLAMIS'.split()
LIVER = 'CREAT_TX GTIME GSTATUS TXKID FINAL_MELD_PELD_LAB_SCORE COLD_ISCH'.split()
YESNO = {'Y': 1, 'N': 0}
SCR = (0.000001, 25.)


def _mapped(s, values, missing=np.nan):
    return s.map(values).fillna(missing).to_numpy(dtype=np.float32, na_value=np.nan)


def numeric_key(col):
    missing = col.isin(['', '.', '0'])
    if not col[~missing].str.fullmatch(r'[1-9]\d{0,17}').all():
        raise ValueError('noncanonical numeric registry key')
    return col.where(~missing, '0').to_numpy(dtype=np.int64)


def opaque_key(col):
    if not col.str.fullmatch(r'[\x21-\x7e]{0,32}').all():
        raise ValueError('unexpected episode/form key encoding')
    return col.where(~col.isin(['.', '0']), '').to_numpy(dtype='S32')


def project(export, table, columns, transform):
    chunks = [transform(f) for f in export.frames(table+'.csv', columns, CHUNKS)]
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def _tx_block(f):
    f = f.loc[f.DATA_TRANSPLANT.eq('Y')]
    return {'pt': numeric_key(f.PT_CODE), 'donor': numeric_key(f.DONOR_ID), 'tx': dates(f.TX_DATE),
            'year': number(f.TX_DATE.str[-4:], 1987, 2026).astype(np.float32)}


def inception(export, table):
    rich = {'KIDPAN_DATA': KIDNEY, 'THORACIC_DATA': THORACIC, 'LIVER_DATA': LIVER}
    audit = {'source_records': 0, 'transplants': 0}
    people = []
    def convert(raw):
        audit['source_records'] += len(raw)
        if table == 'KIDPAN_DATA':
            people.append(numeric_key(raw.PT_CODE))
        out = _tx_block(raw)
        f = raw.loc[raw.DATA_TRANSPLANT.eq('Y')]
        audit['transplants'] += len(f)
        if table not in rich:
            return out
        n = lambda col, lo, hi: number(f[col], lo, hi)
        out.update(uid=opaque_key(f.TRR_ID_CODE), age=n('AGE', 0, 110), female=_mapped(f.GENDER, {'F': 1, 'M': 0}),
                   creat_donor=n('CREAT_DON', *SCR), age_donor=n('AGE_DON', 0, 110), bmi_donor=n('BMI_DON_CALC', 8, 100),
                   bmi=n('BMI_CALC', 8, 100), bsa=bsa_m2(n('HGT_CM_CALC', 30, 250), n('WGT_KG_CALC', 2, 350)).astype('f4'),
                   don_ty=_mapped(f.DON_TY, {'L': 1, 'C': 0, 'F': 2}, -1).astype('i1'))
        if table == 'KIDPAN_DATA':
            g = n('GSTATUS_KI', 0, 1)
            t = n('GTIME_KI', -100_000, 100_000)
            ci = n('COLD_ISCH_KI', -100_000, 100_000)
            s = n('CREAT1Y', -100_000, 100_000)
            out.update(organ=_mapped(f.ORGAN, {'KI': 1, 'KP': 2, 'PA': 3}, 0).astype('i1'), kdpi=kdpi(f.KDPI),
                       kdri=n('KDRI_RAO', 0, 50), hla=n('HLAMIS', 0, 6), cold=np.where((ci >= 0)&(ci <= 72), ci, np.nan),
                       scr=n('CREAT_TRR', *SCR), time=t, graft_status=g, dwfg=_mapped(f.DWFG_KI, YESNO, -1).astype('i1'),
                       cause=kidney_cause(t, g, f.DWFG_KI.to_numpy()), dgf=_mapped(f.FIRST_WK_DIAL, YESNO, -1).astype('i1'),
                       scr6=n('CREAT6M', *SCR), scr12=n('CREAT1Y', *SCR), bad_cold=(ci < 0)|(ci > 72), bad_scr=(s <= 0)|(s > 25),
                       initial_cpra=np.where(dates(f.INIT_DATE)<out['tx'],number(f.INIT_CPRA.str.rstrip('%'),0,100),np.nan),
                       trr_validated=np.where(f.STATUS_TRR.eq('V'),dates(f.VAL_DT_TRR,validation=True),np.nan))
        elif table == 'THORACIC_DATA':
            graft = n('GTIME', 0, 100_000)
            fail = n('GSTATUS', 0, 1)
            death = np.where(n('PSTATUS', 0, 1) == 1, n('PTIME', 0, 100_000), np.nan)
            competitor = ((fail == 1) & np.isfinite(graft)) | (np.isfinite(death) & (death <= graft))
            end = np.where(np.isfinite(graft) & np.isfinite(fail), np.fmin(graft, death), np.nan)
            out.update(organ=_mapped(f.ORGAN, {'HR': 1, 'LU': 2, 'HL': 3}, 0).astype('i1'),
                       scr=n('CREAT_TRR', *SCR), terminal=out['tx']+end, competitor=competitor,
                       dial=_mapped(f.DIAL_PRIOR_TX, YESNO), vad=n('VAD_DEVICE_TY_TRR', 1, 10),
                       wl=opaque_key(f.WL_ID_CODE), listed=dates(f.INIT_DATE), hla=n('HLAMIS',0,6),
                       simultaneous=f.TXKID.isin(['R', 'L', 'E', 'B', 'Y']).to_numpy())
        else:
            t = n('GTIME', 0, 100_000)
            e = n('GSTATUS', 0, 1)
            out.update(scr=n('CREAT_TX', *SCR), time=t, cause=np.where(np.isfinite(t)&np.isfinite(e), e, -1).astype('i1'),
                       simultaneous=f.TXKID.isin(['R', 'L', 'E', 'B', 'Y']).to_numpy(), meld=n('FINAL_MELD_PELD_LAB_SCORE', 0, 100),
                       cold=n('COLD_ISCH', 0, 72))
        return out

    data = project(export, table, BASE+COMMON+rich[table] if table in rich else BASE, convert)
    if table in rich and ((data['uid'] == b'').any() or len(np.unique(data['uid'])) != len(data['uid'])):
        raise ValueError(f'nonunique episode key in {table}')
    audit.update(missing_patient=int((data['pt']==0).sum()), missing_donor=int((data['donor']==0).sum()))
    if people:
        audit['patients_in_all_records'] = int(len(np.unique(np.concatenate(people))))
    return data, audit


def exact_pairs(donor, recipient, kidney_bearing, eligible):
    take = np.flatnonzero(kidney_bearing & (donor > 0))
    take = take[np.argsort(donor[take], kind='stable')]
    _, start, count = np.unique(donor[take], return_index=True, return_counts=True)
    a, b = take[start[count==2]], take[start[count==2]+1]
    ok = eligible[a] & eligible[b] & (recipient[a] != recipient[b]) & (recipient[a] > 0) & (recipient[b] > 0)
    return np.c_[a[ok], b[ok]]


def kidney_audit(k, pairs):
    out = {'organ_records': {n: int((k['organ']==i).sum()) for i,n in enumerate(('waitlist_excluded', 'KI', 'KP', 'PA')) if i},
           'kdpi_observed': int(np.isfinite(k['kdpi']).sum()), 'kdpi_mean_percent': float(np.nanmean(k['kdpi'])),
           'day_zero': int((k['time']==0).sum()), 'negative_days': int((k['time']<0).sum()),
           'cold_outliers': int(k['bad_cold'].sum()), 'year1_scr_outliers': int(k['bad_scr'].sum()),
           'exact_mate_pairs': len(pairs)}
    for code, name in [(0,'deceased'),(1,'living'),(2,'foreign')]:
        ok = np.isin(k['organ'], [1,2]) & (k['don_ty']==code)
        out[name] = {'n': int(ok.sum()), 'dgf_positive': int((ok&(k['dgf']==1)).sum()),
                     'dgf_reported': int((ok&(k['dgf']>=0)).sum()),
                     'dwfg_positive': int((ok&(k['dwfg']==1)).sum()), 'gstatus_positive': int((ok&(k['graft_status']==1)).sum()),
                     'year1_scr_observed': int((ok&np.isfinite(k['scr12'])).sum())}
    for field in ('dgf', 'graft_status'):
        known = np.isin(k[field][pairs], [0,1]).all(1)
        pair_y = k[field][pairs[known]]
        discordant = pairs[known][pair_y[:, 0]!=pair_y[:, 1]]
        out['mate_'+field] = {'known_pairs': int(known.sum()), 'discordant': len(discordant)}
        if field == 'graft_status':
            for feature in ('cold','scr12'):
                x = k[feature][discordant]
                keep = np.isfinite(x).all(1)
                out['mate_'+field][feature] = {'known_pairs': int(keep.sum()),
                                              'mean_absolute_difference': float(np.mean(np.abs(x[keep,0]-x[keep,1])))}
    return out


def kidney_crossmatch(export,k):
    from .registry_inputs import clock_days
    index = pd.Index(k['uid'])
    found = np.zeros(len(index),bool)
    x = np.full((len(index),5),np.nan,'f4')
    pairs = [(f'CTECH{i}',f'CRES{i}') for i in range(1,6)]
    flow = [f'{c}_CELL_DONE_XMAT_FLOW_CYTOMETRY' for c in 'BTH']
    ahg = [f'{c}_CELL_DONE_XMAT_AHG' for c in 'BTH']
    columns = ['TRR_ID_CODE','PRA1','PRA2','SERUM_DT_RECENT',*flow,*ahg,*[c for p in pairs for c in p]]
    n_serum = n_timed = n_early_qa = pra = positive = weak = 0
    coded = {'P':1,'POSITIVE':1,'W':1,'WEAK POSITIVE':1,'N':0,'NEGATIVE':0}
    for f in export.frames('KIDPAN_PRA_CROSSMATCH_DATA.csv',columns,CHUNKS):
        j = index.get_indexer(opaque_key(f.TRR_ID_CODE))
        if (j<0).any() or len(np.unique(j))!=len(j) or found[j].any():
            raise ValueError('unexpected KIDPAN crossmatch join cardinality')
        found[j] = True
        p = np.fmax(number(f.PRA1.str.rstrip('%'),0,100),number(f.PRA2.str.rstrip('%'),0,100))
        s = f.CRES1.str.strip().str.upper()
        pra += int((p>0).sum())
        positive += int(s.isin(['POSITIVE','P']).sum())
        weak += int(s.isin(['WEAK POSITIVE','W']).sum())
        q = np.full((len(f),2),np.nan,'f4')
        for method,result in pairs:
            technique = f[method].str.strip().str.upper()
            val = _mapped(f[result].str.strip().str.upper(),coded)
            for i,labels in enumerate((['FLOW','FCXM','FLOW CYTOMETRY'],['ANTI-GLOBULIN','AHG','AHG-CDC','AHG CDC'])):
                q[:,i] = np.fmax(q[:,i],np.where(technique.isin(labels),val,np.nan))
        def tested(fields):
            codes = f[fields].to_numpy()
            return np.select([np.isin(codes,['Y','1']).any(1),np.isin(codes,['N','0']).all(1)],[1.,0.],default=np.nan)
        serum = clock_days(f.SERUM_DT_RECENT)
        tx = k['tx'][j]
        timed = serum<=tx
        n_serum += int(np.isfinite(serum).sum())
        n_timed += int(timed.sum())
        n_early_qa += int((k['trr_validated'][j]<tx).sum())
        x[j[timed]] = np.c_[p,tested(flow),tested(ahg),q][timed]
    return x,{'linked':int(found.sum()),'total':len(found),'any_pra_positive':pra,'cres1_positive':positive,
              'cres1_weak_positive':weak,'serum_clock_observed':n_serum,'pre_tx_specimen':n_timed,
              'strictly_pre_tx_validated':n_early_qa,
              'known_flow_results_with_proxy':int(np.isfinite(x[:,3]).sum()),'known_ahg_results_with_proxy':int(np.isfinite(x[:,4]).sum())}


def living_data(export, k, config):
    cols = 'DONOR_ID AGE_DON GENDER KI_CREAT_PREOP ORG_RECOVERY_DT POSTOP_TEST_DT KIDNEY_RECOV PREDON_HGT PREDON_WGT'.split()
    def donor_block(f):
        h, w = number(f.PREDON_HGT, 30, 250), number(f.PREDON_WGT, 2, 350)
        return {'key': numeric_key(f.DONOR_ID), 'age': number(f.AGE_DON, 0, 110), 'female': _mapped(f.GENDER, {'F':1,'M':0}),
                'day': dates(f.ORG_RECOVERY_DT), 'post': dates(f.POSTOP_TEST_DT), 'year': number(f.ORG_RECOVERY_DT.str[-4:],1987,2026),
                'scr': number(f.KI_CREAT_PREOP, *SCR), 'kidney': f.KIDNEY_RECOV.eq('1').to_numpy(),
                'bsa': bsa_m2(h,w).astype('f4')}
    d = project(export, 'LIVING_DONOR_DATA', cols, donor_block)
    index = pd.Index(d['key'])
    if not index.is_unique or (d['key']==0).any():
        raise ValueError('living donor identifiers are not a valid unique join key')
    cols = 'DONOR_ID FOL_CD CREAT HYPERTENSION PX_STAT_DT CREAT_DT STATUS_LDF'.split()
    def fol_block(f):
        return {'link': index.get_indexer(numeric_key(f.DONOR_ID)), 'code': number(f.FOL_CD, 0, 999),
                'scr': number(f.CREAT, *SCR), 'htn': _mapped(f.HYPERTENSION, YESNO, -1).astype('i1'),
                'status': dates(f.PX_STAT_DT), 'meas': dates(f.CREAT_DT), 'validated': f.STATUS_LDF.eq('V').to_numpy()}
    fol = project(export, 'LIVING_DONOR_FOLLOWUP_DATA', cols, fol_block)
    if (fol['link'] < 0).any():
        raise ValueError('donor follow-up table has unknown donor key')
    age = d['age'][fol['link']]
    t = fol['meas'] - d['day'][fol['link']]
    a = fol['status'] - d['day'][fol['link']]
    followup, raw_capture = {}, {}
    tgt_scr, tgt_htn = np.full(len(index), np.nan, 'f4'), np.full(len(index), -1, 'i1')
    lo, hi = config['living_window_days']
    for code in (6,10,20,998):
        ok = fol['code']==code
        matched = fol['link'][ok]
        if len(matched) != len(np.unique(matched)):
            raise ValueError('living follow-up has multiple records per donor and nominal visit')
        has = np.isfinite(fol['scr'])
        followup[str(code)] = {'forms': int(ok.sum()), 'valid_scr': int((ok&has).sum()),
                               'negative_measured_days': int((ok&(t<0)).sum()), 'reported_htn': int((ok&(fol['htn']==1)).sum())}
        if code != 10:
            continue
        strict = ok & fol['validated'] & (a >= lo) & (a <= hi)
        strict_scr = strict & (t >= lo) & (t <= hi) & has
        tgt_scr[fol['link'][strict_scr]] = fol['scr'][strict_scr]
        tgt_htn[fol['link'][strict]] = fol['htn'][strict]
        observed = np.zeros(len(index), bool)
        observed[fol['link'][ok&has]] = True
        for start,end in ((2005,2012),(2013,2023)):
            in_era = d['kidney'] & (d['year'] >= start) & (d['year'] <= end)
            raw_capture[f'{start}-{end}'] = {'eligible': int(in_era.sum()), 'observed': int((in_era&observed).sum())}
    linked = index.get_indexer(k['donor'])
    living = k['don_ty']==1
    select = living & np.isin(k['organ'], [1,2]) & (linked >= 0)
    rows = np.flatnonzero(select)
    ix = linked[rows]
    f, e = d['female'][ix], egfr_2021(d['scr'][ix],d['age'][ix],d['female'][ix])
    ratio = d['bsa'][ix]/k['bsa'][rows]
    x = np.column_stack([d['age'][ix],f,d['scr'][ix],e,d['bsa'][ix],k['age'][rows],k['female'][rows],k['bsa'][rows],
                         k['bmi'][rows],ratio,k['hla'][rows],k['scr'][rows],k['year'][rows]])
    dyad = {'rows': rows, 'x': x, 'scr': tgt_scr[ix], 'htn': tgt_htn[ix]}
    audit = {'donors': len(index), 'forms': len(fol['link']), 'followup_donors': int(len(np.unique(fol['link']))),
             'valid_donor_creatinine': int(np.isfinite(fol['scr']).sum()), 'scr_ge_1.5': int((fol['scr'] >= 1.5).sum()),
             'linked': int((living & (linked>=0)).sum()), 'link_denominator': int(living.sum()), 'followup': followup,
             'capture_eras': raw_capture, 'before_donation_postop_date': int((d['post'] < d['day']).sum()),
             'postop_after_aux_date': int((d['post']>config['aux_cutoff_ordinal']).sum()),
             'dyads_preop_and_recipient_creat12': int((np.isfinite(d['scr'][ix])&np.isfinite(k['scr12'][rows])).sum())}
    return dyad,audit


def thoracic_targets(landmark, terminal, competitor, episode, day, ready, measured, alive, report, scr, horizon, window):
    n = len(landmark)
    origin, end = landmark[episode], terminal[episode]
    usable = np.isfinite(ready) & np.isfinite(origin) & (day <= end)
    prior = usable & (day <= origin) & (ready <= origin) & (report == 1)
    late = usable & (day <= origin) & (ready > origin) & (report == 1)
    post = usable & (day > origin)
    first = np.full(n, np.inf)
    np.minimum.at(first, episode[post&(report==1)], day[post&(report==1)])
    last = landmark.copy()
    np.maximum.at(last, episode[post&(report>=0)], day[post&(report>=0)])
    comp = np.asarray(competitor, bool)
    renal = np.isfinite(first) & (~comp | (first < terminal))
    cause = np.where(renal, 1, np.where(comp, 2, 0)).astype('i1')
    stop = np.where(renal, first, np.where(comp, terminal, last))
    gap = stop-landmark
    prevalent = np.zeros(n, bool)
    prevalent[episode[prior]] = True
    admissible = np.isfinite(landmark) & (terminal > landmark) & ~prevalent
    survival_known = admissible & np.isfinite(gap) & (gap > 0)
    tie = comp & (first == terminal) & np.isfinite(first)
    lab_day = np.where(np.isfinite(measured), measured, day)
    lag = np.abs(lab_day-origin-horizon)
    before = np.where(renal, first, np.where(comp, terminal, np.inf))
    good = post & alive & (lab_day > origin) & (lab_day < before[episode]) & (lab_day <= end) & np.isfinite(scr) & (lag <= window)
    i = np.flatnonzero(good)
    i = i[np.lexsort((i, lab_day[i], lag[i], episode[i]))]
    _, pick = np.unique(episode[i], return_index=True)
    y = np.full(n, np.nan, 'f4')
    y[episode[i[pick]]] = scr[i[pick]]
    y[~admissible] = np.nan
    return {'cause': np.where(survival_known, cause, -1).astype('i1'), 'time': np.where(survival_known, gap, np.nan).astype('f4'),
            'lab': y, 'admitted': admissible, 'ties': int((tie&admissible).sum()),
            'prevalent': int(prevalent.sum()), 'delayed_prior_reports': int(len(np.unique(episode[late])))}


DRUGS = {
    'tac': 'PROGRAF GENERICTACROLIMUS ENVARSUSXR ASTAGRAFXL',
    'csa': 'NEORAL SANDIMMUNE GENGRAF GENERICCYCLOSPORIN SANGCYA',
    'mtor': 'RAPAMUNE ZORTRESS GENERICSIROLIMUS',
    'bela': 'NULOJIX',
}


def thoracic_forms(export, th):
    base = 'TRR_ID_CODE TRR_FOL_ID_CODE PT_CODE PX_STAT_DATE VAL_DT_TRF MEASUREMENT_DATE PX_STAT GRF_STAT STATUS_TRF CREAT EJFRAC FEV BMI CHRONIC_DIAL RENAL_TX'.split()
    index = pd.Index(th['uid'])
    def trf(f):
        episode = index.get_indexer(opaque_key(f.TRR_ID_CODE))
        pt = numeric_key(f.PT_CODE)
        if (episode<0).any() or not np.array_equal(pt, th['pt'][episode]):
            raise ValueError('thoracic follow-up failed absolute patient/episode join')
        d, v, m = dates(f.PX_STAT_DATE), dates(f.VAL_DT_TRF, validation=True), dates(f.MEASUREMENT_DATE)
        y = f.CHRONIC_DIAL.eq('Y')|f.RENAL_TX.eq('Y')
        n = f.CHRONIC_DIAL.eq('N')&f.RENAL_TX.eq('N')
        return {'episode': episode.astype('i4'), 'form': opaque_key(f.TRR_FOL_ID_CODE), 'day': d,
                'ready': np.where(f.STATUS_TRF.eq('V')&(d>=th['tx'][episode]),availability(d,v,m),np.nan), 'measured': m,
                'alive': (f.PX_STAT.eq('A')&f.GRF_STAT.eq('Y')).to_numpy(), 'scr': number(f.CREAT,*SCR),
                'ef': number(f.EJFRAC, .001,100), 'fev': number(f.FEV,.001,300), 'bmi': number(f.BMI,8,100),
                'report': np.select([y,n], [1,0], default=-1).astype('i1')}
    a = project(export,'THORACIC_FOLLOWUP_DATA',base,trf)
    fidx = pd.Index(a['form'])
    if not fidx.is_unique or (a['form']==b'').any():
        raise ValueError('thoracic follow-up form ids are not unique')
    all_flags = [s for s in export.header('THORACIC_IMMUNO_FOLLOWUP_DATA.csv') if s.endswith('_MAINT_CUR')]
    found = np.zeros(len(fidx), bool)
    a['reported'] = np.zeros(len(fidx), bool)
    for name in DRUGS:
        a[name] = np.full(len(fidx), -1, 'i1')
    for f in export.frames('THORACIC_IMMUNO_FOLLOWUP_DATA.csv',base[:2]+all_flags,CHUNKS):
        idx = fidx.get_indexer(opaque_key(f.TRR_FOL_ID_CODE))
        if ((idx<0).any() or len(np.unique(idx)) != len(idx) or found[idx].any()
                or not np.array_equal(opaque_key(f.TRR_ID_CODE), th['uid'][a['episode'][idx]])):
            raise ValueError('non-bijective immunosuppression form/episode join')
        found[idx] = True
        a['reported'][idx] = np.isin(f[all_flags].to_numpy(), ['0','1']).any(1)
        for name,s in DRUGS.items():
            a[name][idx] = drug_state(f[[v+'_MAINT_CUR' for v in s.split()]].to_numpy())
    if not found.all():
        raise ValueError('thoracic immunosuppression follow-up missing linked forms')
    del a['form']
    audit = {'forms': len(fidx), 'episode_links': int(len(np.unique(a['episode']))), 'immuno_links': int(found.sum()),
             'reporting_known': int(a['reported'].sum()), 'reporting_unknown': int((~a['reported']).sum()),
             'validation_and_clock_valid': int(np.isfinite(a['ready']).sum()),
             'organ_counts': {n:int((th['organ']==i).sum()) for i,n in enumerate(('HR','LU','HL'),1)}}
    for name in DRUGS:
        yes = a[name]==1
        y = a['scr'][yes & np.isfinite(a['scr'])]
        audit[name] = {'active':int(yes.sum()),'known_none':int((a[name]==0).sum()),
                       'scr_observed':len(y),'median_scr':float(np.median(y)) if len(y) else None}
    return a,audit


def _last(values, order, eligible, episode, n):
    i = order[eligible[order]&np.isfinite(values[order])]
    _, first = np.unique(episode[i[::-1]], return_index=True)
    j = i[::-1][first]
    out = np.full(n,np.nan,'f4')
    out[episode[j]] = values[j]
    return out


def thoracic_views(th, a, config):
    ep, day, ready = (a[name] for name in ('episode','day','ready'))
    n = len(th['pt'])
    order = np.lexsort((np.arange(len(ep)), day, ready,ep))
    first = np.full(n,np.inf)
    ok = np.isfinite(ready) & a['alive']
    np.minimum.at(first,ep[ok],ready[ok])
    out = {}
    for mode,landmark in (('thoracic90',th['tx']+90),('thoracic365',first+365)):
        allowed = ok & (ready<=landmark[ep])
        hist = {f:_last(a[f],order,allowed,ep,n) for f in ('scr','ef','fev','bmi')}
        cni = [_last(np.where(a[f]>=0,a[f],np.nan),order,allowed,ep,n) for f in DRUGS]
        count = np.bincount(ep[allowed],minlength=n)
        region = np.select([np.isfinite(hist['ef'])&~np.isfinite(hist['fev']),~np.isfinite(hist['ef'])&np.isfinite(hist['fev']),
                            np.isfinite(hist['ef'])&np.isfinite(hist['fev'])],[1,2,3],default=0).astype('i1')
        targets = thoracic_targets(landmark,th['terminal'],th['competitor'],ep,day,ready,a['measured'],a['alive'],a['report'],
                                   a['scr'],config['thoracic_lab_horizon'],config['thoracic_lab_window'])
        targets['landmark'] = landmark
        x = np.column_stack([th['age_donor'],th['creat_donor'],th['bmi_donor'],th['age'],th['female'],th['bmi'],th['scr'],
                             th['year'],th['dial'],th['vad'],th['hla'],count,hist['scr'],hist['bmi'],*cni,
                             th['organ']==1,th['organ']==2,hist['ef'],hist['fev']])
        out[mode] = (x,region,targets)
    return out


def cni_next_visit(th, a, cap):
    from .registry_inputs import historical_renal_exposure
    ep = a['episode']
    take = np.flatnonzero(a['alive'] & np.isfinite(a['ready']) & (a['day'] < th['terminal'][ep]))
    order = take[np.lexsort((a['day'][take],ep[take]))]
    s,e = order[:-1],order[1:]
    valid = ((ep[s]==ep[e]) & (a['ready'][s]<a['day'][e]) & np.isfinite(a['scr'][s])
             & ((a['tac'][s]==1) ^ (a['csa'][s]==1)) & (a['mtor'][s]!=1) & (a['bela'][s]!=1))
    s,e = s[valid],e[valid]
    year = a['day'][s].astype('datetime64[D]').astype('datetime64[Y]').astype(int)+1970
    hist = historical_renal_exposure(a,cap)
    i = ep[s]
    x = np.column_stack([th['age'][i],th['female'][i],year,th['organ'][i]==1,th['organ'][i]==2,a['scr'][s],a['bmi'][s],
                         a['ready'][s]-th['tx'][i],hist[s],th['vad'][i],th['dial'][i]])
    return i,x,(a['tac'][s]==1).astype('i1'),a['scr'][e]-a['scr'][s]
