from collections import Counter
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from scipy.special import softmax, xlogy
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .archives import sha256
from .contracts import assign_folds, fold_split
from .geometry import power_path, tv_anchor
from .maths import component_max, component_rank


PUBLIC = ('UCI_CKD','UAE','GSE230858','GSE275824','GSE131179','GSE142667','GSE75693',
          'Gut','Oral','Yozgat_phase','Yozgat_week','Serum')


class CompositionFit:
    def __init__(self, p, group, day, option):
        self.option = option
        _, _, borrow, exact_tv = option
        unique, counts = np.unique(group, return_counts=True)
        balanced = 1 / counts[np.searchsorted(unique, group)]
        self.days = np.unique(day)
        self.targets = {}
        self.p, self.day, self.balanced = p, day, balanced
        self.root = np.sqrt(p)
        for dest in self.days:
            same = day == dest
            mass = balanced[same].copy()
            local = p[same]
            if borrow and same.sum() < 8:
                near = (~same)&(np.abs(day-dest)<=borrow)
                if near.any():
                    mass = np.r_[mass, .35 * balanced[near] / (1+np.abs(day[near]-dest))]
                    local = np.concatenate((local, p[near]))
            self.targets[dest] = self._center(local,mass,exact_tv)

    @staticmethod
    def _center(p,w,exact_tv):
        if exact_tv:
            return tv_anchor(p,w)
        a = np.square(w@np.sqrt(p))
        return a/a.sum()

    def predict(self, origin, t0, t1):
        rate, power, borrow, _ = self.option
        if np.any(t1 <= t0):
            raise ValueError('composition target must occur strictly after origin')
        a = np.empty_like(origin)
        for t in np.unique(t1):
            rows = t1==t
            if t in self.targets:
                a[rows] = self.targets[t]
            else:
                closest = int(np.argmin(np.abs(self.days-t)))
                if borrow and abs(self.days[closest]-t) <= borrow:
                    a[rows] = self.targets[self.days[closest]]
                else:
                    a[rows] = origin[rows]
        frac = -np.expm1(-rate*(t1-t0)/(5.+np.maximum(t0,0.)))
        return power_path(origin,a,frac,power)


class ExactAtlasFit:
    def __init__(self,p,g,t,key,borrow=0.):
        from riemannian_ou import edges
        from simplex_duality_v4 import atlas, CLOCKS, GRID
        self.targets = atlas(p,g,t,False)[0]
        self.family, clock = GRID[key]
        self.clock = CLOCKS[clock]
        self.borrow = borrow
        self.pairs = {}
        if borrow:
            pairs,_ = edges(g,t)
            i,j = pairs.T
            for pair in np.unique(np.c_[t[i],t[j]],axis=0):
                ok = (t[i]==pair[0])&(t[j]==pair[1])
                if ok.sum()>=4:
                    self.pairs[tuple(pair)] = (np.sqrt(p[i[ok]]),np.sqrt(p[j[ok]]))

    def predict(self,origin,t0,t1):
        from simplex_duality_v4 import huber_path
        from v3_math import fraction
        family = self.family
        if family=='LOCF':
            return origin.copy()
        j = 0 if family=='normalized_median' else 2 if family=='spherical_power' else 1
        a = np.stack([self.targets[t][j] if t in self.targets else p for t,p in zip(t1,origin)])
        if self.borrow:
            for lag in np.unique(np.c_[t0,t1],axis=0):
                if tuple(lag) not in self.pairs:
                    continue
                mask = (t0==lag[0])&(t1==lag[1])
                x,y = self.pairs[tuple(lag)]
                w = softmax((np.sqrt(origin[mask])@x.T)/.12,axis=1)
                q = np.square(w@y)
                a[mask] = (1-self.borrow)*a[mask]+self.borrow*q/q.sum(1,keepdims=True)
        f = fraction(t0,t1,*self.clock)
        if family=='Huber':
            return huber_path(origin,a,f[:,None],1./origin.shape[1])
        return power_path(origin,a,f,{'spherical_power':.25,'exact_power':.65}.get(family,1.))


def _forecaster(p,g,t,option):
    return ExactAtlasFit(p,g,t,*option) if len(option)==2 else CompositionFit(p,g,t,option)


def _forecast_rows(fit,p,g,t,*,with_features=False):
    from riemannian_ou import edges
    ij,_ = edges(g,t)
    a,b = ij.T
    loss, features = [],[]
    for i,j in zip(np.array_split(a,max(1,len(a)//96+1)),np.array_split(b,max(1,len(a)//96+1))):
        x = p[i]
        pred = fit.predict(x,t[i],t[j])
        loss.append(.5*np.abs(pred-p[j]).sum(1))
        if with_features:
            features.append(np.c_[-xlogy(x,x).sum(1),np.log1p(t[j]-t[i]),np.log1p((x>0).sum(1)),
                                  .5*np.abs(pred-x).sum(1)])
    base = (np.concatenate(loss),g[a],t[a],t[b],.5*np.abs(p[a]-p[b]).sum(1))
    return (*base,np.concatenate(features)) if with_features else base


def drift_scale(features,loss,group,penalty):
    _,i,n = np.unique(group,return_inverse=True,return_counts=True)
    weight = 1./n[i]
    weight /= weight.mean()
    scaler = StandardScaler().fit(features,sample_weight=weight)
    fit = Ridge(alpha=penalty).fit(scaler.transform(features),np.log(np.clip(loss,.02,1.)),sample_weight=weight)
    return lambda x: np.exp(np.clip(fit.predict(scaler.transform(x)),np.log(.08),0.))


def _macro(values, groups):
    _,i,n = np.unique(groups,return_inverse=True,return_counts=True)
    return np.bincount(i,weights=values)/n


def _average_ci(diff, config):
    rng = np.random.default_rng(config['seed']+99)
    return [float(a) for a in np.quantile([rng.choice(diff,len(diff)).mean() for _ in range(config['bootstraps'])],[.025,.975])]


def _select_composition(p,g,t,grid):
    totals = np.zeros(len(grid))
    for a,b in GroupKFold(n_splits=3).split(t,groups=g):
        for j,opt in enumerate(grid):
            fit = _forecaster(p[a],g[a],t[a],opt)
            loss,who,*_ = _forecast_rows(fit,p[b],g[b],t[b])
            totals[j] += _macro(loss,who).sum()
    return grid[int(np.argmin(totals))]


def composition(p,g,t,digest,early,config):
    from simplex_duality_v4 import atlas, score_rows, select
    g = np.unique(g, return_inverse=True)[1]
    if np.any(np.bincount(g)<2):
        raise ValueError('composition group has no strictly ordered forecast pairs')
    grid = [tuple(a) for a in config['composition_grid']]
    parts, sizes = [], Counter()
    folds = assign_folds(g,np.zeros(len(g)),config['seed'],config['folds'])
    hits = Counter()
    radii = []
    for f in range(config['folds']):
        test = np.flatnonzero(folds==f)
        dev = np.flatnonzero(folds!=f)
        gd = np.unique(g[dev])
        ncal = min(len(gd)-6,max(config['composition_calibration_groups'],len(gd)//2))
        if ncal < 1:
            raise ValueError('insufficient independent groups for composition assessment')
        cg0 = np.random.default_rng(config['seed']+101+f).permutation(gd)[:ncal]
        take = np.isin(g[dev],cg0)
        proper,cal = dev[~take],dev[take]
        best = _select_composition(p[dev],g[dev],t[dev],grid)
        sizes[str(grid.index(best))] += 1
        fitted = _forecaster(p[dev],g[dev],t[dev],best)
        v6,who,t0,t1,locf = _forecast_rows(fitted,p[test],g[test],t[test])
        legacy = select(p[dev],g[dev],t[dev])
        aa,_ = atlas(p[dev],g[dev],t[dev],False)
        result = score_rows(p[test],g[test],t[test],aa,{'selected':legacy['selected']})
        if not np.array_equal(result[['who','from','to']].to_numpy(),np.c_[who,t0,t1]):
            raise AssertionError('v4 comparator changed the paired forecast denominator')
        parts.append(np.c_[v6,result.selected_TV.to_numpy(),locf,who,t0,t1])
        best = _select_composition(p[proper],g[proper],t[proper],grid)
        pp,pg,pt = p[proper],g[proper],t[proper]
        oof = [_forecast_rows(_forecaster(pp[a],pg[a],pt[a],best),pp[b],pg[b],pt[b],with_features=True)
               for a,b in GroupKFold(n_splits=3).split(pt,groups=pg)]
        scale = drift_scale(*(np.concatenate([r[j] for r in oof]) for j in (5,0,1)),config['composition_scale_penalty'])
        fitted = _forecaster(pp,pg,pt,best)
        ca,cg,*_,xc = _forecast_rows(fitted,p[cal],g[cal],t[cal],with_features=True)
        te,tg,*_,xt = _forecast_rows(fitted,p[test],g[test],t[test],with_features=True)
        q = component_rank(ca/scale(xc),cg,config['alpha'])
        radius = np.minimum(1.,q*scale(xt))
        hits['covered_components'] += int((component_max((te>radius).astype(float),tg)==0).sum())
        hits['test_components'] += len(np.unique(tg))
        hits['insufficient_rank_folds'] += int(not np.isfinite(q))
        hits['unit_radius_pairs'] += int((radius==1).sum())
        radii.extend(_macro(radius,tg))
    a = np.concatenate(parts)
    outcome = {'status':'measured','source_sha256':digest,'people':len(np.unique(g)), 'n_profiles':len(p),
               'n_features':int(p.shape[1]),'selected_candidate_counts':dict(sizes),'conformal':dict(hits),
               'tv_radius_person_mean':float(np.mean(radii))}
    idxs = {'all_ordered':np.ones(len(a),bool)}
    if early is not None:
        idxs['day5_to_day6'] = (a[:,4]==early[0])&(a[:,5]==early[1])
    for name,ok in idxs.items():
        v6,v4,persist = [_macro(a[ok,j],a[ok,3]) for j in range(3)]
        outcome[name] = {'pairs':int(ok.sum()), 'participants':len(v6),'v6_tv':float(v6.mean()),'matched_v4_tv':float(v4.mean()),
                         'persistence_tv':float(persist.mean()), 'delta_vs_v4_ci95':_average_ci(v6-v4,config)}
    return outcome


def _diagnostic_predict(x,y,test,counts,ps):
    from v5_frontier.diagnostic_pilot import KernelFit, _logistic, transform_assay
    mode = 'log' if counts else 'native'
    base = KernelFit(x,mode+'_ridge',ps)
    ridge = _logistic(base.training,y,5.).predict_proba(base.embed(test))[:,1]
    raw = transform_assay(x,'clr' if counts else mode,ps)
    ev = transform_assay(test,'clr' if counts else mode,ps)
    mean = raw.mean(0)
    var = raw.var(0)
    pooled = max(1.e-8,float(np.median(var[var>0]))) if (var>0).any() else 1.
    z = (raw-mean)/np.sqrt(.5*var+.5*pooled)
    t = (ev-mean)/np.sqrt(.5*var+.5*pooled)
    keep = np.argsort(-np.abs(z[y==1].mean(0)-z[y==0].mean(0)),kind='stable')[:max(8,min(128,int(np.sqrt(len(mean)))))]
    sparse = _logistic(z[:,keep]/np.sqrt(len(keep)),y,5.).predict_proba(t[:,keep]/np.sqrt(len(keep)))[:,1]
    rel = 'clr' if counts else mode
    geo = KernelFit(x,rel+'_ridge' if counts else rel+'_shrink',ps)
    mixed = _logistic(geo.training,y,5.).predict_proba(geo.embed(test))[:,1]
    return np.column_stack([ridge,mixed,.5*ridge+.5*sparse])


def diagnostic_weights(gains,prior,temperature):
    g, p = np.asarray(gains,float), np.asarray(prior,float)
    uncertainty = g.std(0,ddof=1)/np.sqrt(len(g))
    return softmax(np.log(p) + g.mean(0)/np.hypot(uncertainty,temperature))


def diagnosis(data,config):
    from v5_frontier.diagnostic_pilot import group_folds
    x,y,g = data.x,data.y,data.groups
    seed,ps = config['seed'],config['clr_pseudocount']
    raw = np.zeros((len(y),3))
    chosen = np.zeros(len(y))
    counts = Counter()
    for f,(dev,test) in enumerate(group_folds(y,g,5,seed)):
        gain = []
        for a,b in group_folds(y[dev],g[dev],4,seed+f+1):
            p = _diagnostic_predict(x[dev[a]],y[dev[a]],x[dev[b]],data.counts,ps)
            auc = np.array([roc_auc_score(y[dev[b]],p[:,j]) for j in range(p.shape[1])])
            gain.append(auc-auc[0])
        weights = diagnostic_weights(gain,config['diagnostic_prior'],config['diagnostic_temperature'])
        raw[test] = _diagnostic_predict(x[dev],y[dev],x[test],data.counts,ps)
        chosen[test] = raw[test] @ weights
        counts[str(int(np.argmax(weights)))] += 1
    groups = [np.flatnonzero(g==i) for i in np.unique(g)]
    rng = np.random.default_rng(seed+240)
    diffs=[]
    for _ in range(config['bootstraps']):
        j = np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
        if 0 < y[j].sum() < len(j):
            diffs.append(roc_auc_score(y[j],chosen[j])-roc_auc_score(y[j],raw[j,0]))
    return {'status':'measured','source_sha256':data.digest,'people':len(groups),'specimens':len(y),'positive':int(y.sum()),
            'n_features':int(x.shape[1]), 'v6_auc':float(roc_auc_score(y,chosen)),
            'matched_ridge_auc':float(roc_auc_score(y,raw[:,0])), 'candidate1_auc_descriptive':float(roc_auc_score(y,raw[:,1])),
            'candidate2_auc_descriptive':float(roc_auc_score(y,raw[:,2])), 'v6_brier':float(np.mean((y-chosen)**2)),
            'paired_delta_ci95':[float(a) for a in np.quantile(diffs,[.025,.975])], 'selector_counts':dict(counts)}


def uci_benchmark(path,config):
    if path.suffix.casefold()=='.arff':
        if path.name.casefold()!='chronic_kidney_disease_full.arff' or path.stat().st_size>200_000:
            raise ValueError('supply the canonical full UCI CKD ARFF')
        raw = path.read_text(encoding='utf-8-sig')
    else:
        with zipfile.ZipFile(path,'r') as archive:
            members = [m for m in archive.infolist() if PurePosixPath(m.filename).name=='chronic_kidney_disease_full.arff']
            if len(members)!=1 or members[0].file_size>200_000:
                raise ValueError('supply the canonical ARFF directly when the UCI ZIP contains a nested RAR')
            raw = archive.read(members[0]).decode('utf-8-sig')
    attributes, body = raw.lower().split('@data',maxsplit=1)
    attrs = [s.strip().split(maxsplit=2) for s in attributes.splitlines() if s.strip().startswith('@attribute')]
    fields = [a[1].strip("'") for a in attrs]
    rows,ambiguous,trailing = [],0,0
    for line in body.splitlines():
        if not line.strip() or line.strip().startswith('%'):
            continue
        r = [x.strip() for x in line.split(',')]
        if len(r)==26:
            if r[-1]=='':
                trailing+=1
                r=r[:-1]
            else:
                ambiguous+=1
                r=r[:18]+['?']*6+[r[-1]]
        if len(r)!=25 or r[-1] not in {'ckd','notckd'}:
            raise ValueError('UCI ARFF label or row width not verified')
        rows.append(r)
    if len(rows)!=400 or len(fields)!=25:
        raise ValueError('UCI archive does not match the canonical 400-record version')
    df = pd.DataFrame(rows,columns=fields)
    y = df.pop(fields[-1]).eq('ckd').to_numpy(int)
    num = [a[1].strip("'") for a in attrs[:-1] if a[2].strip() in {'numeric','real','integer'}]
    cat = [c for c in df if c not in num]
    for c in num:
        df[c] = pd.to_numeric(df[c],errors='coerce')
    prep = ColumnTransformer([('numeric',make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler()),num),
                              ('nominal',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)])
    ridge,boost = np.zeros(len(df)),np.zeros(len(df))
    for a,b in StratifiedKFold(n_splits=5,shuffle=True,random_state=config['seed']).split(df,y):
        z0,z1 = prep.fit_transform(df.iloc[a]),prep.transform(df.iloc[b])
        ridge[b] = LogisticRegression(C=1.,max_iter=500).fit(z0,y[a]).predict_proba(z1)[:,1]
        boost[b] = HistGradientBoostingClassifier(max_leaf_nodes=7,max_iter=120,l2_regularization=2.,early_stopping=False).fit(z0,y[a]).predict_proba(z1)[:,1]
    return {'status':'measured','source_sha256':sha256(path),'n':len(df),'positive':int(y.sum()),'ambiguous_fields':ambiguous,
            'trailing_comma_rows':trailing,'ridge_auc':float(roc_auc_score(y,ridge)), 'boost_auc':float(roc_auc_score(y,boost)),
            'scope':'cross-sectional diagnosis; one row per deposited case, no repeat-person key'}


def serum_audit():
    from public_sources import zenodo_schema
    result = zenodo_schema(inspect_matrices=True)
    info = result['audited_members']
    name = 'metabolomics_sample_metadata.xlsx'
    sample_count = info[name]['metadata_rows']
    if sample_count!=226 or sum(info[name]['exact_overlap_to_main_sample_ID_by_field'].values())!=0:
        raise ValueError('serum sample metadata differs from verified export')
    out = {'status':'blocked','reason':'no verified one-specimen-per-person statement or recipient crosswalk',
           'specimens':sample_count, 'n_groups':info[name]['distinct_nonmissing_by_field']['Group'],
           'exact_sample_overlap':info[name]['exact_overlap_to_main_sample_ID_by_field']['Sample ID'],
           'metadata_sha256':info[name]['uncompressed_member_sha256']}
    for mode in ('NEG','POS'):
        trial = info[f'serum_metabolomics_{mode}_processed.xlsx']
        sheets = trial['sheet_schema']
        matching = [x for x in sheets.values() if x['matched_header_sample_IDs']==sample_count]
        if len(matching)!=1 or not trial['payload_read']:
            raise ValueError('serum assay axis is not uniquely matched to metadata')
        out[mode] = {'matched_specimens':sample_count,'n_features':matching[0]['numeric_profile_rows'],'sha256':trial['sha256']}
    return out


def run_public(name,config,uci_archive):
    from v5_frontier.sources import load_composition, load_diagnosis, load_uae
    if name in ('GSE142667','GSE75693'):
        return {'status':'blocked','reason':'missing verified specimen-to-recipient crosswalk'}
    if name.startswith('GSE'):
        return diagnosis(load_diagnosis(name),config)
    if name=='UCI_CKD':
        return uci_benchmark(Path(uci_archive),config)
    if name=='UAE':
        from .experiments import uae_benchmark
        return uae_benchmark(load_uae(),config)
    if name=='Serum':
        return serum_audit()
    return composition(*load_composition(name),config)
