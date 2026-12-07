"""Exact finite empirical marginal games; all patient-level values stay in memory."""
import math
from collections import Counter
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from public_benchmarks import mean_agreements,booster
from public_sources import geo_data
from cohort_audit import group_splits
from v3_math import SEED,mean_ci


def coalition_game(predict,x,bg,labels):
    """v(S)=mean_b f(x_S,b_-S). A single actual reference row supplies all missing blocks."""
    x,bg=np.asarray(x,float),np.asarray(bg,float);labels=np.asarray(labels)
    if x.ndim!=2 or bg.ndim!=2 or x.shape[1]!=bg.shape[1] or labels.shape!=(x.shape[1],) or not len(x) or not len(bg) or not np.isfinite(x).all() or not np.isfinite(bg).all():raise ValueError('incompatible game inputs')
    names,code=np.unique(labels,return_inverse=True);d=len(names)
    if not 1<=d<=12:raise ValueError('exact matrix budget 1..12 players')
    v=np.empty((1<<d,len(x)));chunk=max(1,8192//(len(x)*len(bg)))
    for i in range(0,len(v),chunk):
        ks=np.arange(i,min(i+chunk,len(v)));mask=((ks[:,None]>>code)&1).astype(bool)
        hybrid=np.where(mask[:,None,None,:],x[None,:,None,:],bg[None,None,:,:]);z=np.asarray(predict(hybrid.reshape(-1,x.shape[1])),float)
        if z.ndim!=1 or not np.isfinite(z).all():raise ValueError('one finite scalar prediction required')
        v[ks]=z.reshape(len(ks),len(x),len(bg)).mean(2)
    if np.max(abs(v[-1]-predict(x)))>1e-12:raise ArithmeticError('grand coalition differs from fitted function')
    return v


def allocate(v):
    v=np.asarray(v,float);d=(len(v)-1).bit_length()
    if v.ndim!=2 or not d or len(v)!=1<<d:raise ValueError('incomplete subset lattice')
    ph=np.zeros((v.shape[1],d));all_masks=np.arange(len(v));sizes=np.array([int(m).bit_count() for m in all_masks]);weights=np.array([1/(d*math.comb(d-1,k)) for k in range(d)])
    for j in range(d):
        off=all_masks[all_masks&(1<<j)==0];ph[:,j]=weights[sizes[off]]@(v[off|(1<<j)]-v[off])
    if np.max(abs(v[0]+ph.sum(1)-v[-1]))>1e-12:raise ArithmeticError('coalition efficiency failed')
    return ph


def ambiguity_certificate(games):
    """Outer width bound if model identity could vary independently at each coalition.
    Actual identified widths keep one model consistent across the entire game.
    """
    z=np.asarray(games,float)
    if z.ndim!=3 or len(z)==0 or not np.isfinite(z).all():raise ValueError('expected finite model x subset x observation games')
    w=np.ptp(z,axis=0);d=(len(w)-1).bit_length()
    if len(w)!=1<<d or not d:raise ValueError('incomplete coalition lattice')
    cap=np.zeros((w.shape[1],d))
    for j in range(d):
        for s in range(len(w)):
            if not s&(1<<j):cap[:,j]+=(w[s]+w[s|(1<<j)])/(d*math.comb(d-1,s.bit_count()))
    return cap


def atomic_values(v,lab):
    """Restriction to unions of whole blocks is exactly the quotient characteristic function."""
    _,code=np.unique(lab,return_inverse=True);g=int(max(code))+1;idx=np.arange(1<<g)
    masks=(((idx[:,None]>>code)&1)*(1<<np.arange(len(code)))).sum(1)
    return v[masks]


def partition_ranks(v,phi,lab):
    block=atomic_values(v,lab);psi=allocate(block)
    z={k:[] for k in ('signed','magnitude')}
    for name in np.unique(lab):
        part=phi[:,lab==name];z['signed'].append(abs(part.sum(1)).mean());z['magnitude'].append(abs(part).sum(1).mean())
    z['coalition']=abs(psi).mean(0);return z,float(np.max(abs(block[0]+psi.sum(1)-block[-1])))


def candidate_set():
    specs={}
    for c in (.1,.5,2.,8.):
        for r in (0.,.5,1.):
            specs[f'EN_C{c}_l1{r}']=lambda c=c,r=r:make_pipeline(StandardScaler(),LogisticRegression(C=c,l1_ratio=r,solver='saga',tol=1e-6,max_iter=10000,random_state=SEED))
    for leaf in (3,7):
        for reg in (.2,2.):
            specs[f'GB_{leaf}_{reg}']=lambda leaf=leaf,reg=reg:HistGradientBoostingClassifier(max_iter=55,max_leaf_nodes=leaf,min_samples_leaf=9,l2_regularization=reg,learning_rate=.07,early_stopping=False,random_state=SEED)
    for depth in (2,4):
        for s in (0,1,2):
            specs[f'RF_{depth}_seed{s}']=lambda depth=depth,s=s:RandomForestClassifier(n_estimators=48,max_depth=depth,min_samples_leaf=4,max_features='sqrt',random_state=SEED+s,n_jobs=1)
    return specs


def _auc_ci(y,p):
    a,b=p[y==1],p[y==0];u=(a[:,None]>b).astype(float)+.5*(a[:,None]==b);rng=np.random.default_rng(SEED+61)
    wa=rng.multinomial(len(a),np.full(len(a),1/len(a)),size=10000);wb=rng.multinomial(len(b),np.full(len(b),1/len(b)),size=10000)
    return {'auc':roc_auc_score(y,p),'ci95':np.quantile(((wa@u)*wb).sum(1)/(len(a)*len(b)),[.025,.975]).tolist()}


def rashomon(x,y,who,lab,features):
    specs=candidate_set();eps=.02;n,d=x.shape;g=len(np.unique(lab));pwidth=np.zeros(n);fw=np.zeros((n,d));gw=np.zeros((n,g));best=np.zeros(n);avg=np.zeros(n);sizes=Counter();selected=Counter();outer=[];maxerr=0.;certificate=np.zeros((n,g))
    for fold,(tr,te) in enumerate(group_splits(who,5,SEED)):
        inner=list(group_splits(who[tr],3,SEED+81+fold));scores={};bg=np.random.default_rng(SEED+fold).choice(tr,8,replace=False)
        for k,make in specs.items():
            pred=np.full(len(tr),np.nan)
            for a,b in inner:pred[b]=make().fit(x[tr[a]],y[tr[a]]).predict_proba(x[tr[b]])[:,1]
            scores[k]=roc_auc_score(y[tr],pred)
        winner=max(scores,key=scores.get);active=[k for k in specs if scores[k]>=scores[winner]-eps-1e-14];sizes[len(active)]+=1;selected.update(active);ps=[];fs=[];gs=[];lattices=[]
        for k in active:
            m=specs[k]().fit(x[tr],y[tr]);f=lambda a:m.predict_proba(a)[:,1];v=coalition_game(f,x[te],x[bg],np.arange(d));ph=allocate(v);block=atomic_values(v,lab);gg=allocate(block);lattices.append(block);ps.append(f(x[te]));fs.append(ph);gs.append(gg)
            maxerr=max(maxerr,np.max(abs(v[0]+ph.sum(1)-ps[-1])),np.max(abs(v[0]+gg.sum(1)-ps[-1])))
            if k==winner:best[te]=ps[-1]
        certificate[te]=ambiguity_certificate(lattices)
        pwidth[te]=np.ptp(ps,axis=0);fw[te]=np.ptp(fs,axis=0);gw[te]=np.ptp(gs,axis=0);avg[te]=np.mean(ps,axis=0);outer.append({'selected_count':len(active),'best_inner_oof_auc':scores[winner],'minimum_selected_inner_auc':min(scores[k] for k in active)})
    if np.any(gw>certificate+1e-12):raise ArithmeticError('model-consistent width exceeds oscillation bound')
    mx=gw.max(1);den=pwidth.mean();rng=np.random.default_rng(SEED+29);ix=rng.integers(n,size=(10000,n));dv=pwidth[ix].mean(1);valid=dv>0
    return {'people':n,'candidate_count':len(specs),'candidate_names':list(specs),'epsilon_AUROC':eps,'selected_size_fold_counts':dict(sizes),'candidate_inclusion_fold_counts':dict(selected),'development_cv':outer,'heldout_inner_winner':_auc_ci(y,best),'heldout_uniform_ensemble':_auc_ci(y,avg),
            'prediction_width':mean_ci(pwidth),'largest_feature_width':mean_ci(fw.max(1)),'largest_group_width':mean_ci(mx),'largest_group_minus_prediction_width':mean_ci(mx-pwidth),
            'separable_certificate_max_group_width':mean_ci(certificate.max(1)),'certificate_minus_attained_max_width':mean_ci(certificate.max(1)-mx),'max_positive_certificate_violation':max(0.,float((gw-certificate).max())),
            'feature_widths':{k:mean_ci(v) for k,v in zip(features,fw.T)},'group_widths':{k:mean_ci(v) for k,v in zip(np.unique(lab),gw.T)},
            'rashomon_ratio_mean_max_group_width_over_mean_prediction_width':float(mx.mean()/den) if den>0 else None,'ratio_paired_ci95':np.quantile(mx[ix].mean(1)[valid]/dv[valid],[.025,.975]).tolist() if valid.any() else None,'ratio_bootstraps_defined':int(valid.sum()),'maximum_efficiency_residual':maxerr,
            'scope':'Ranges across a finite inner-CV performance-equivalent candidate set, not all equally valid models or uncertainty in an individual causal effect. Same outer-training 8-row background, probabilities in every game. The ratio is a ratio of recipient means, not a proportion of candidates.'}


def series(acc):
    x,y,who,features,lab,audit=geo_data(acc);folds=list(group_splits(who,5,SEED)) if who is not None else None;d=x.shape[1];rng=np.random.default_rng(SEED);prng=np.random.default_rng(SEED+141);perms=[lab]+[prng.permutation(lab) for _ in range(64)];vectors=[{k:[] for k in ('signed','magnitude','coalition')} for _ in perms];err=0.;oof=np.full(len(y),np.nan);descbg=np.random.default_rng(SEED+8).choice(len(y),8,replace=False)
    for k in range(len(folds) if folds else 12):
        if folds:
            tr,te=folds[k];w=np.ones(len(tr));bg=np.random.default_rng(SEED+k).choice(tr,8,replace=False)
        else:
            tr=te=np.arange(len(y));w=rng.exponential(size=len(y));w/=w.mean();bg=descbg
        m=booster(SEED+k).fit(x[tr],y[tr],sample_weight=w);v=coalition_game(m.decision_function,x[te],x[bg],np.arange(d));ph=allocate(v)
        if folds:oof[te]=m.predict_proba(x[te])[:,1]
        for jj,ls in enumerate(perms):
            vals,e=partition_ranks(v,ph,ls);err=max(err,e)
            for mode,val in vals.items():vectors[jj][mode].append(val)
    out={}
    for mode in vectors[0]:
        z=mean_agreements(vectors[0][mode],1);base=[mean_agreements(v[mode],1) for v in vectors[1:]];taus=[a['tau'] for a in base if a['tau'] is not None]
        out[mode]={'observed':z,'permutation_mean_tau':np.mean(taus) if taus else None,'permutation_tau_q025_q975':np.quantile(taus,[.025,.975]).tolist() if taus else None,'permutation_mean_jaccard':np.mean([a['jaccard'] for a in base]), 'upper_tail_MC_p':(1+sum(t>=z['tau']-1e-14 for t in taus))/(1+len(taus)) if z['tau'] is not None and taus else None,'defined_permutations':len(taus),'group_importances':dict(zip(np.unique(lab),np.mean(vectors[0][mode],axis=0)))}
    return {**audit,'games':out,'features':features,'groups':len(np.unique(lab)),'coalitions_per_partition':2**len(np.unique(lab)),'matched_permutations':64,'max_raw_margin_efficiency_residual':err,'oof_performance':_auc_ci(y,oof) if folds else None,'rashomon':rashomon(x,y,who,lab,features) if folds else None,'resampling':'Five recipient-grouped folds.' if folds else 'Descriptive same-specimen perturbations only: 57 specimens from 53 recipients, no verified repeat crosswalk. No patient-level performance or inference.'}


def run():
    return {'series':{k:series(k) for k in ['GSE230858','GSE142667']},'seed':SEED,'interpretation':'Exact marginal Shapley over a finite 8-row reference background. Same fitted raw margin, same background, same partition across fits for each permutation. Atomic values recomputed from each shuffled quotient lattice; not re-labeled old group scores. Different background semantics from frozen tree-path-dependent v2. Monte Carlo upper tail is a size-preserving label-randomization diagnostic, not evidence of pathway activation.'}
