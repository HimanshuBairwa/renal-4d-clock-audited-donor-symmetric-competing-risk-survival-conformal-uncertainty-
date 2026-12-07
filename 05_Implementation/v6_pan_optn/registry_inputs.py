import numpy as np
import pandas as pd

from .contracts import number
from .star_data import CHUNKS, DRUGS, YESNO, _mapped, numeric_key, opaque_key, project


HISTORY_ARRAYS = {'seq_offsets','seq_values','seq_days'}
DONOR_EXTRA = 'NON_HRT_DON WARM_ISCH_TM_DON HIST_HYPERTENS_DON HIST_DIABETES_DON LT_KI_GLOMERUL_COUNT RT_KI_GLOMERUL_COUNT COD_CAD_DON'.split()
DONOR_DIABETES_HISTORY = {'1':0.,'2':1.,'3':1.,'4':1.,'5':1.}


def clock_days(s):
    days = np.full(len(s),np.nan,dtype=np.float64)
    present = (s.notna() & ~s.isin(['','.'])).to_numpy()
    for fmt in ('%m/%d/%Y','%d%b%Y:%H:%M:%S.%f','%d%b%Y:%H:%M:%S','%Y-%m-%d',
                '%m/%d/%Y %H:%M:%S','%Y-%m-%d %H:%M:%S'):
        rows = np.flatnonzero(present & np.isnan(days))
        if not len(rows):
            break
        parsed = pd.to_datetime(s.iloc[rows],format=fmt,errors='coerce')
        days[rows] = (parsed-pd.Timestamp('1970-01-01')).dt.total_seconds().to_numpy(dtype=np.float64)/86400.
    return days


def ragged_history(modalities, landmarks, rows, cap):
    position = np.full(len(landmarks),-1,'i4')
    position[rows] = np.arange(len(rows))
    idx,slots,days,tags = [],[],[],[]
    widths = [x.shape[1] for _,_,_,x in modalities]
    for i,(episode,start,ready,_) in enumerate(modalities):
        cutoff = landmarks[episode]
        eligible = (position[episode]>=0)&np.isfinite(start)&np.isfinite(ready)&(start<=ready)&(ready<=cutoff)
        take = np.flatnonzero(eligible).astype('i4')
        idx.append(take)
        slots.append(position[episode[take]])
        days.append((ready[take]-cutoff[take]).astype('f4'))
        tags.append(np.full(len(take),i,'i1'))
    old,who,t,m = (np.concatenate(a) for a in (idx,slots,days,tags))
    order = np.lexsort((old,m,t,who))
    who_sort = who[order]
    counts = np.bincount(who_sort,minlength=len(rows))
    end = np.cumsum(counts)[who_sort]
    order = order[np.arange(len(order))>=end-cap]
    keep = np.minimum(counts,cap)
    values = np.full((len(order),sum(widths)+len(widths)),np.nan,'f4')
    values[:,sum(widths):] = 0
    left = 0
    for i,((_,_,_,x),width) in enumerate(zip(modalities,widths)):
        hit = m[order]==i
        values[hit,left:left+width] = x[old[order[hit]]]
        values[hit,sum(widths)+i] = 1.
        left += width
    return {'seq_offsets':np.r_[0,np.cumsum(keep)],'seq_values':values,'seq_days':t[order]}


def gather_history(study, rows):
    offsets,x,t = (study[k] for k in ('seq_offsets','seq_values','seq_days'))
    loc = np.maximum(rows,0)
    start = offsets[loc]
    n = np.where(rows>=0,offsets[loc+1]-start,0)
    padded = np.arange(n.max(initial=0))
    good = padded<n[...,None]
    v = np.full((*good.shape,x.shape[-1]),np.nan,'f4')
    days = np.zeros(good.shape,'f4')
    pos = (start[...,None]+padded)[good]
    v[good],days[good] = x[pos],t[pos]
    return v,days,good


def thoracic_inputs(export, thoracic, forms):
    wl = thoracic['wl']
    _,ix,count = np.unique(wl,return_index=True,return_counts=True)
    use = ix[(count==1)&(wl[ix]!=b'')]
    listing = pd.Index(wl[use])
    cols = 'WL_ID_CODE CHG_DATE CHANGEDATE CPRA CURRTHERONDIALYSIS CURRTHERMECHVENT CURRTHERDOBUTAMINE'.split()
    counts = {'records':0,'unique_listing_links':0,'availability_proxy_admitted':0}
    def block(f):
        counts['records'] += len(f)
        j = listing.get_indexer(opaque_key(f.WL_ID_CODE))
        ok = j>=0
        counts['unique_listing_links'] += int(ok.sum())
        f,j = f.loc[ok],use[j[ok]]
        event,received = clock_days(f.CHG_DATE),clock_days(f.CHANGEDATE)
        ok = ((event>=thoracic['listed'][j])&(event<=received)&(received<thoracic['tx'][j]))
        counts['availability_proxy_admitted'] += int(ok.sum())
        state = np.c_[number(f.CPRA,0,100),*[_mapped(f[c],{'Y':1,'N':0,'1':1,'0':0}) for c in cols[4:]]]
        return {'episode':j[ok].astype('i4'),'event':event[ok],'ready':received[ok],'x':state[ok].astype('f4')}
    history = project(export,'THORACIC_WLHISTORY_DATA',cols,block)
    audits = {'waitlist':counts}
    for name,key,index in (('THORACIC_MCS_DEVICE','WL_ID_CODE',listing),
                           ('THORACIC_ADDTL_HLA','TRR_ID_CODE',pd.Index(thoracic['uid'])),
                           ('THORACIC_IMMUNO_DISCHARGE_DATA','TRR_ID_CODE',pd.Index(thoracic['uid']))):
        matches,n = 0,0
        for f in export.frames(name+'.csv',[key],CHUNKS):
            j = index.get_indexer(opaque_key(f[key]))
            matches += int((j>=0).sum())
            n += len(f)
        audits[name] = {'records':n,'linked_to_episode_or_listing':matches,'used_as_timed_predictors':0}
    keep = forms['alive'] & np.isfinite(forms['ready'])
    state = np.column_stack([forms[k][keep] for k in ('scr','bmi','ef','fev')] +
                            [np.where(forms[k][keep]>=0,forms[k][keep],np.nan) for k in DRUGS]).astype('f4')
    return [(forms['episode'][keep],forms['day'][keep],forms['ready'][keep],state),
            (history['episode'],history['event'],history['ready'],history['x'])],audits


def deceased_donor_inputs(export,k):
    def block(f):
        fields = [_mapped(f[c],YESNO) for c in ('NON_HRT_DON','HIST_HYPERTENS_DON')]
        fields.append(_mapped(f.HIST_DIABETES_DON,DONOR_DIABETES_HISTORY))
        fields.extend(number(f[c],0,1000) for c in ('WARM_ISCH_TM_DON','LT_KI_GLOMERUL_COUNT','RT_KI_GLOMERUL_COUNT'))
        fields.append(number(f.COD_CAD_DON,0,999))
        return {'key':numeric_key(f.DONOR_ID),'validated':f.STATUS_DDR.eq('V').to_numpy(),
                'qa_day':clock_days(f.VAL_DT_DDR),'x':np.column_stack(fields)}
    bundle = project(export,'DECEASED_DONOR_DATA',['DONOR_ID','STATUS_DDR','VAL_DT_DDR',*DONOR_EXTRA],block)
    index = pd.Index(bundle['key'])
    if not index.is_unique or (bundle['key']==0).any():
        raise ValueError('deceased donor features require one validated row per donor key')
    j = index.get_indexer(k['donor'])
    matched = (j>=0)&(k['don_ty']==0)
    safe = np.maximum(j,0)
    usable = matched & bundle['validated'][safe]
    x = np.full((len(j),bundle['x'].shape[1]),np.nan,'f4')
    x[usable] = bundle['x'][j[usable]]
    return x,{'verified_keys_linked':int(matched.sum()),'validated_procurement_links':int(usable.sum()),
              'strictly_pre_tx_validated':int((usable & (bundle['qa_day'][safe]<k['tx'])).sum())}


def historical_renal_exposure(forms,cap):
    order = np.flatnonzero(forms['alive']&np.isfinite(forms['ready']))
    order = order[np.lexsort((order,forms['day'][order],forms['ready'][order],forms['episode'][order]))]
    result = np.full((len(forms['episode']),3),np.nan,'f4')
    if not len(order):
        return result
    e,d,r,s = [forms[k][order] for k in ('episode','day','ready','scr')]
    i = np.arange(len(order))
    same = np.r_[False,e[1:]==e[:-1]]
    start = np.maximum.accumulate(np.where(same,0,i))
    prev = np.r_[-1,np.maximum.accumulate(np.where(np.isfinite(s),i,-1))[:-1]]
    dt_lab = d-d[np.maximum(prev,0)]
    good = (prev>=start)&(dt_lab>0)&np.isfinite(s)
    result[order[good],0] = (s[good]-s[prev[good]])/dt_lab[good]*365.
    dt = np.where(same,np.minimum(np.diff(r,prepend=r[0]),cap),0.)
    for j,key in enumerate(('tac','csa'),1):
        active = forms[key][order]==1
        cumulative = np.cumsum(dt*np.r_[False,active[:-1]])
        result[order,j] = cumulative-cumulative[start]
    return result
