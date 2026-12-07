from hashlib import sha256

import numpy as np


def clock_gate(event, available, origin):
    e, a, o = map(np.asarray, (event, available, origin))
    return np.isfinite(e) & np.isfinite(a) & np.isfinite(o) & (e <= a) & (a < o)


def prefix_history(episodes, event, available, values, landmarks, rows, cap):
    e, a, v, ep, rows, cutoff = map(np.asarray, (event, available, values, episodes, rows, landmarks))
    if (v.ndim != 2 or ep.shape != e.shape or e.shape != a.shape or ep.ndim != 1 or len(v) != len(ep)
            or np.any((ep < 0) | (ep >= len(cutoff))) or len(np.unique(rows)) != len(rows) or cap < 1):
        raise ValueError('unaligned or invalid clocked inputs')
    slot = np.full(len(cutoff), -1)
    slot[rows] = np.arange(len(rows))
    idx = np.flatnonzero((slot[ep] >= 0) & clock_gate(e, a, cutoff[ep]) & np.isfinite(v).any(1))
    keys = [*np.nan_to_num(v[idx], nan=np.inf).T, e[idx], a[idx], slot[ep[idx]]]
    idx = idx[np.lexsort(keys)]
    who, ready = slot[ep[idx]], a[idx]
    start = np.flatnonzero(np.r_[True, (who[1:] != who[:-1]) | (ready[1:] != ready[:-1])]) if len(who) else np.empty(0, int)
    values = np.column_stack((v[idx], a[idx] - e[idx]))
    valid = np.isfinite(values)
    weights = np.add.reduceat(valid.astype(int), start, axis=0)
    sums = np.add.reduceat(np.where(valid, values, 0.), start, axis=0)
    means = np.divide(sums, weights, where=weights>0, out=np.full(sums.shape, np.nan))
    who = who[start]
    count = np.bincount(who, minlength=len(rows))
    use = np.arange(len(who)) >= np.cumsum(count)[who] - cap
    days = ready[start] - cutoff[rows[who]]
    return {'seq_offsets':np.r_[0, np.cumsum(np.minimum(count, cap))],
            'seq_days':days[use].astype('f8'), 'seq_values':means[use].astype('f4')}


HISTORY_MODALITIES = {
    'followup':('scr','bmi','ef','fev','tac','csa','mtor','bela'),
    'listing':('cpra','dialysis','ventilation','dobutamine'),
    'mcs':('mcs_value',), 'hla':('hla_value',), 'discharge':('discharge_value',), 'cni_trough':('cni_trough',),
}
RENAL_KINETICS = ('scr_velocity', 'scr_accel', 'kdigo_300_48h', 'cni_trough_decay')
HISTORY_CHANNELS = (*[c for cs in HISTORY_MODALITIES.values() for c in cs],
                    *('modality_'+k for k in HISTORY_MODALITIES), *RENAL_KINETICS, 'annotation_lag')


def renal_kinetics(event, available, scr, trough, origin, *, trough_decay_days):
    e,a,s,c = (np.asarray(v,float) for v in (event, available, scr, trough))
    if e.ndim != 1 or not all(v.shape==e.shape for v in (a,s,c)):
        raise ValueError('renal kinetics need aligned event and availability days')
    use = clock_gate(e,a,origin)

    def values(x):
        j = np.flatnonzero(use & np.isfinite(x) & (x>0.))
        j = j[np.lexsort((x[j],e[j]))]
        t, start, count = np.unique(e[j],return_index=True,return_counts=True)
        return t,np.add.reduceat(x[j],start)/count

    t,v = values(s)
    velocity = accel = rise = np.nan
    if len(t) >= 2:
        gap = np.diff(t)
        slopes = np.diff(np.log1p(v))/gap
        velocity = slopes[-1]
        if len(slopes) >= 2:
            accel = (slopes[-1]-slopes[-2]) / ((gap[-1]+gap[-2])/2.)
        recent = (t < t[-1]) & (t >= t[-1]-2.)
        if recent.any():
            rise = float(np.round(v[-1]-v[recent].min(), 7) >= .3)
    t,v = values(c)
    decay = np.nan
    if len(t):
        if trough_decay_days is None or not np.isfinite(trough_decay_days) or trough_decay_days <= 0.:
            raise ValueError('a validated trophic decay time in days is required for CNI troughs')
        weights = np.exp((t-t[-1])/trough_decay_days)
        decay = np.average(v,weights=weights)
    return np.array([velocity,accel,rise,decay])


def merge_history(legacy,tokens,landmarks,rows,cap,*,lane,trough_decay_days=None):
    if lane not in {'strict','recorded'}:
        raise ValueError('unknown history clock lane')
    rows, landmarks = np.asarray(rows,int), np.asarray(landmarks,float)
    offs, days, old = (legacy[k] for k in ('seq_offsets','seq_days','seq_values'))
    if offs.shape!=(len(rows)+1,) or offs[-1]!=len(days) or old.shape!=(len(days),14):
        raise ValueError('invalid v6 history schema')
    width = len(HISTORY_CHANNELS)
    pos = np.full(len(landmarks),-1)
    pos[rows] = np.arange(len(rows))
    ep_parts,e_parts,a_parts,value_parts = [],[],[],[]
    renal = []
    audit = {'legacy_tokens_available':len(days),'legacy_tokens_used':0,
             'exact_duplicate_tokens':0,'ambiguous_key_tokens':0,'sources':{}}
    for name,(ep,e,a,key,v) in sorted(tokens.items()):
        cols = HISTORY_MODALITIES[name]
        ep,e,a,key,v = map(np.asarray,(ep,e,a,key,v))
        if (ep.ndim!=1 or e.shape!=ep.shape or a.shape!=ep.shape or key.shape!=ep.shape
                or v.shape!=(len(ep),len(cols)) or np.any((ep<0)|(ep>=len(pos)))):
            raise ValueError('misaligned history token provenance')
        linked = (pos[ep]>=0)&np.isfinite(landmarks[ep])
        eligible = linked & clock_gate(e,a,landmarks[ep])
        good = eligible & np.isfinite(v).any(1)
        index = np.flatnonzero(good & (key!=b''))
        index = index[np.lexsort((key[index],ep[index]))]
        same = (ep[index[1:]]==ep[index[:-1]]) & (key[index[1:]]==key[index[:-1]])
        if same.any():
            starts = np.flatnonzero(same & ~np.r_[False,same[:-1]])
            ends = np.flatnonzero(same & ~np.r_[same[1:],False])+2
            for i,j in zip(starts,ends):
                ids = index[i:j]
                first = ids[0]
                exact = ((e[ids]==e[first]).all() and (a[ids]==a[first]).all()
                         and np.array_equal(v[ids],np.broadcast_to(v[first],v[ids].shape),equal_nan=True))
                if exact:
                    good[ids[1:]] = False
                    audit['exact_duplicate_tokens'] += len(ids)-1
                else:
                    good[ids] = False
                    audit['ambiguous_key_tokens'] += len(ids)
        u = np.full((int(good.sum()),width-1),np.nan,'f4')
        u[:,[HISTORY_CHANNELS.index(k) for k in cols]] = v[good]
        u[:,HISTORY_CHANNELS.index('modality_'+name)] = 1.
        ep_parts.append(ep[good]); e_parts.append(e[good]); a_parts.append(a[good]); value_parts.append(u)
        if name in ('followup','cni_trough') and good.any():
            renal.append(np.column_stack((ep[good],e[good],a[good],
                                          v[good,cols.index('scr')] if name=='followup' else np.full(len(u),np.nan),
                                          v[good,0] if name=='cni_trough' else np.full(len(u),np.nan))))
        audit['sources'][name] = {'rows':len(v),'unlinked_or_no_origin':int((~linked).sum()),
                                 'clock_rejected':int((linked&~eligible).sum()),
                                 'missing_payload':int((eligible&~np.isfinite(v).any(1)).sum()),
                                 'admitted_before_cap':len(u)}
    if ep_parts:
        extra = prefix_history(np.concatenate(ep_parts),np.concatenate(e_parts),np.concatenate(a_parts),
                               np.concatenate(value_parts),landmarks,rows,cap)
    else:
        extra = {'seq_offsets':np.zeros(len(rows)+1,int),'seq_days':np.empty(0),'seq_values':np.empty((0,width),'f4')}
    if renal:
        v = np.concatenate(renal)
        v = v[np.argsort(v[:,0],kind='stable')]
        ends = np.flatnonzero(v[1:,0]!=v[:-1,0])+1
        cols = [HISTORY_CHANNELS.index(name) for name in RENAL_KINETICS]
        for episode in np.split(v,ends):
            ep = int(episode[0,0])
            last = extra['seq_offsets'][pos[ep]+1]-1
            extra['seq_values'][last,cols] = renal_kinetics(*episode[:,1:].T,landmarks[ep],
                                                           trough_decay_days=trough_decay_days)
    audit['clocked_tokens_after_cap'] = len(extra['seq_days'])
    if lane=='recorded' and len(days):
        if not np.isin(old[:,12:],(0.,1.)).all() or (old[:,12:].sum(1)!=1).any():
            raise ValueError('invalid legacy modality tag')
        # Strict pre-origin check on legacy relative days (< 0); same-day or future tokens are excluded.
        valid_day = np.isfinite(days) & (days < 0.)
        old_who = np.repeat(np.arange(len(rows)), np.diff(offs))[valid_day]
        old_days = days[valid_day]
        old_sub = old[valid_day]
        payload = np.full((len(old_days),width),np.nan,'f4')
        payload[:,:12] = old_sub[:,:12]
        for j,k in enumerate(('modality_followup','modality_listing')):
            payload[:,HISTORY_CHANNELS.index(k)] = old_sub[:,12+j]
        v = np.concatenate((payload,extra['seq_values']))
        t = np.r_[old_days,extra['seq_days']]
        n = np.bincount(old_who, minlength=len(rows)) + np.diff(extra['seq_offsets'])
        who = np.r_[old_who, np.repeat(np.arange(len(rows)),np.diff(extra['seq_offsets']))]
        order = np.lexsort([*np.nan_to_num(v,nan=np.inf).T,t,who]) if len(who) else np.empty(0,int)
        keep = order[np.arange(len(order))>=np.cumsum(n)[who[order]]-cap] if len(order) else np.empty(0,int)
        audit['legacy_tokens_used'] = int((keep<len(old_days)).sum())
        extra = {'seq_offsets':np.r_[0,np.cumsum(np.minimum(n,cap))],'seq_days':t[keep],'seq_values':v[keep]}
    audit['merged_tokens'] = len(extra['seq_days'])
    audit['rows_with_history'] = int((np.diff(extra['seq_offsets'])>0).sum())
    return extra,audit


def fold_lock(studies, nfold):
    digest = sha256()
    groups, folds = [], []
    for name, study in sorted(studies.items()):
        g, f = np.asarray(study['group']), np.asarray(study['fold'])
        if (g.ndim != 1 or g.shape != f.shape or not np.isfinite(g).all() or (g < 0).any()
                or not np.all(g == g.astype('i8')) or not np.isin(f, np.arange(nfold)).all()):
            raise ValueError('invalid frozen components or folds')
        digest.update(name.encode() + b'\0')
        for a in (g, f):
            digest.update(len(a).to_bytes(8, 'little'))
            digest.update(a.astype('<i8').tobytes())
        groups.append(g)
        folds.append(f)
    g, f = np.concatenate(groups), np.concatenate(folds)
    i = np.argsort(g, kind='stable')
    if np.any((g[i[1:]] == g[i[:-1]]) & (f[i[1:]] != f[i[:-1]])):
        raise ValueError('a locked component crossed cohorts or folds')
    return digest.hexdigest()
