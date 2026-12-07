"""Cohort-isolated public benchmarks. No patient predictions, IDs, or multistudy joins are saved."""
import itertools,math
import numpy as np
from scipy.stats import kendalltau,spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import shap
from public_sources import geo_data,uae_data,zenodo_schema,SEED
from calibration import fit_calibrator,ipcw,evaluate
from cohort_audit import group_splits


def agreement(x,y,k):
    a,b=np.asarray(x,float),np.asarray(y,float)
    if a.shape!=b.shape or a.ndim!=1 or not 0<k<=len(a) or not np.isfinite(a+b).all():raise ValueError('invalid ranking inputs')
    # Include all ties at the k-th cutoff. For entirely flat ranks Kendall tau-b is undefined, not 0.
    aa=set(np.flatnonzero(a>=np.sort(a)[-k]));bb=set(np.flatnonzero(b>=np.sort(b)[-k]));t=kendalltau(a,b).statistic if np.ptp(a)>0 and np.ptp(b)>0 else None
    return {'tau':float(t) if t is not None and np.isfinite(t) else None,'jaccard':len(aa&bb)/len(aa|bb)}


def mean_agreements(vectors,k):
    vals=[agreement(a,b,k) for a,b in itertools.combinations(vectors,2)];t=[x['tau'] for x in vals if x['tau'] is not None]
    return {'tau':float(np.mean(t)) if t else None,'jaccard':float(np.mean([x['jaccard'] for x in vals])),'pairs':len(vals),'tau_defined':len(t),'k_including_cutoff_ties':k}


def exact_shap(predict,X,background):
    """Exact finite-background marginal Shapley enumeration, for a scalar or vector of survival function values."""
    x,b=np.asarray(X,float),np.asarray(background,float);n,d=x.shape
    if b.ndim!=2 or b.shape[1]!=d or not len(b) or not 1<=d<=10:raise ValueError('exact enumeration limited to 1..10 inputs and nonempty training background')
    v=[]
    for mask in range(1<<d):
        on=np.array([bool(mask&(1<<j)) for j in range(d)]);a=np.where(on,x[:,None,:],b[None,:,:]);raw=np.asarray(predict(a.reshape(-1,d)));v.append(raw.reshape(n,len(b),-1).mean(1))
    phi=np.zeros((n,d,v[0].shape[1]));fac=math.factorial(d)
    for mask in range((1<<d)-1):
        s=mask.bit_count();weight=math.factorial(s)*math.factorial(d-1-s)/fac
        for j in range(d):
            if not mask&(1<<j):phi[:,j]+=weight*(v[mask|(1<<j)]-v[mask])
    if not np.allclose(v[0]+phi.sum(axis=1),v[-1],rtol=0,atol=3e-8):raise ArithmeticError('Shapley additivity failure')
    return (phi[:,:,0],v[0][:,0]) if raw.ndim==1 else (phi,v[0])


def booster(seed):return HistGradientBoostingClassifier(max_iter=55,max_leaf_nodes=7,min_samples_leaf=9,l2_regularization=2.,learning_rate=.07,early_stopping=False,random_state=seed)

def fit_horizon(x,y,w,kind,seed):
    ok=w>0
    if len(np.unique(y[ok]))!=2:raise ValueError('insufficient horizon events in development split')
    if kind=='HistGB':return booster(seed).fit(x[ok],y[ok],sample_weight=w[ok])
    m=make_pipeline(StandardScaler(),LogisticRegression(solver='saga',l1_ratio=.5,C=.5,max_iter=2000,tol=1e-6,random_state=seed));return m.fit(x[ok],y[ok],logisticregression__sample_weight=w[ok])


def tree_phi(model,x):
    ex=shap.TreeExplainer(model,feature_perturbation='tree_path_dependent',model_output='raw');val=np.asarray(ex.shap_values(x,check_additivity=False));base=np.asarray(ex.expected_value).reshape(-1)[0];assert val.shape==x.shape
    delta=float(np.max(np.abs(base+val.sum(1)-model.decision_function(x))))
    if delta>2e-5:raise ArithmeticError('raw-margin TreeSHAP not additive')
    return val,delta


def uae():
    d,sha=uae_data();cols=['AgeBaseline','Gender','HistoryDiabetes','eGFRBaseline','sBPBaseline','BMIBaseline'];x=d[cols].astype(float).to_numpy();t=d.TimeToEventMonths.astype(float).to_numpy();c=d.EventCKD35.astype(int).to_numpy();g=d.StudyID.to_numpy();ok=t>0;zero=int((~ok).sum());unknown0=int(c[~ok].sum());x,t,c,g=x[ok],t[ok],c[ok],g[ok];assert np.isfinite(x).all() and len(set(g))==len(g) and np.isin(c,[0,1]).all()
    horizons=[24,48,60];kinds=['ElasticNet','HistGB'];n=len(t);p={k:np.zeros((n,3)) for k in kinds};vals={k:np.zeros((n,len(cols),3)) for k in kinds};tw=np.zeros_like(vals['HistGB']);wt=np.zeros((n,3));truth=np.zeros((n,3),int);folds=list(group_splits(g,5,SEED));all_fold=[];max_tree_err=0.;max_probability_err=0.;crossings={k:0 for k in kinds}
    for fold,(tr,te) in enumerate(folds):
        inner=list(group_splits(g[tr],3,SEED+fold+1));bg=np.random.default_rng(SEED+fold).choice(tr,size=12,replace=False);frec={}
        for kind in kinds:
            models=[];cals=[]
            for j,h in enumerate(horizons):
                pp=np.zeros(len(tr));yy=np.zeros(len(tr),int);ww=np.zeros(len(tr));
                for a,b in inner:
                    A,B=tr[a],tr[b];yt,w=ipcw(t[A],c[A],h,t[A],c[A]);m=fit_horizon(x[A],yt,w,kind,SEED+fold);pp[b]=m.predict_proba(x[B])[:,1];yy[b],ww[b]=ipcw(t[B],c[B],h,t[A],c[A])
                cals.append(fit_calibrator(pp,yy,ww,'platt'));yt,w=ipcw(t[tr],c[tr],h,t[tr],c[tr]);m=fit_horizon(x[tr],yt,w,kind,SEED+fold);models.append(m);truth[te,j],wt[te,j]=ipcw(t[te],c[te],h,t[tr],c[tr])
                if kind=='HistGB':phi,err=tree_phi(m,x[te]);tw[te,:,j]=phi;max_tree_err=max(max_tree_err,err)
            def raw(a):return np.column_stack([cc(mm.predict_proba(a)[:,1]) for mm,cc in zip(models,cals)])
            def survival(a):return 1-np.maximum.accumulate(raw(a),axis=1)
            base_risk=raw(x[te]);crossings[kind]+=int(np.any(np.diff(base_risk,axis=1)<0,axis=1).sum());surv=survival(x[te]);p[kind][te]=1-surv;phi,ref=exact_shap(survival,x[te],x[bg]);vals[kind][te]=phi;max_probability_err=max(max_probability_err,float(abs(ref+phi.sum(1)-surv).max()));frec[kind]=np.mean(abs(phi),axis=0)
        all_fold.append(frec)
    out={};global_rank={k:np.mean(abs(v),axis=0) for k,v in vals.items()}
    for j,h in enumerate(horizons):
        out[str(h)]={'models':{k:evaluate(p[k][:,j],truth[:,j],wt[:,j]) for k in kinds},'mean_abs_survival_SHAP':{k:dict(zip(cols,global_rank[k][:,j].tolist())) for k in kinds},'ENet_vs_HistGB_global':agreement(global_rank['ElasticNet'][:,j],global_rank['HistGB'][:,j],3),'HistGB_raw_TreeSHAP_vs_final_survival_SHAP':agreement(abs(tw[:,:,j]).mean(0),global_rank['HistGB'][:,j],3),'across_outer_folds':{k:mean_agreements([a[k][:,j] for a in all_fold],3) for k in kinds}}
        aa=[agreement(abs(vals['ElasticNet'][i,:,j]),abs(vals['HistGB'][i,:,j]),3) for i in range(n)];tt=[v['tau'] for v in aa if v['tau'] is not None];out[str(h)]['mean_same_person_cross_method']={'tau':float(np.mean(tt)) if tt else None,'jaccard':float(np.mean([v['jaccard'] for v in aa])),'defined_tau':len(tt)}
    hs={}
    for k in kinds:
        local=[mean_agreements([abs(vals[k][i,:,j]) for j in range(3)],3) for i in range(n)];tt=[v['tau'] for v in local if v['tau'] is not None];hs[k]={'global':mean_agreements([global_rank[k][:,j] for j in range(3)],3),'mean_person_horizon_tau':float(np.mean(tt)) if tt else None,'mean_person_horizon_jaccard':float(np.mean([v['jaccard'] for v in local]))}
    return {'cohort':'Al-Shamsi native incident CKD stages 3-5, never linked to transplant data','source':'https://doi.org/10.1371/journal.pone.0199920.s002','sha256':sha,'input_people':len(d),'zero_time_excluded':zero,'events_at_zero_excluded':unknown0,'analyzed':n,'features':cols,'horizons':out,'horizon_stability':hs,'monotonic_projection_needed_person_count':crossings,'max_raw_TreeSHAP_additivity_error':max_tree_err,'max_final_survival_SHAP_additivity_error':max_probability_err,'method':'Group-held-out five folds; three inner folds for IPCW Platt calibration. Six prespecified baseline features. EventCKD35 or censor only; death cause not released. Cumulative-max projected risk across horizons; metrics after projection. Actual SHAP TreeExplainer raw margin plus exact time-indexed survival Shapley on 12 outer-training reference patients (64 coalitions per person). Marginal feature substitution can be off-manifold; ranks not causal. No external validation.'}


def group_importance(phi, labels, mode):
    """Fixed lexical group axis, including after a size-matched label permutation."""
    if mode not in ('abs_signed_sum','total_magnitude'): raise ValueError('unknown group statistic')
    vals=[]
    for g in np.unique(labels):
        v=phi[:,labels==g]
        vals.append(np.mean(abs(v.sum(1))) if mode=='abs_signed_sum' else np.mean(abs(v).sum(1)))
    return np.array(vals)


def geo_predictions(x, y, folds, seed):
    from sklearn.preprocessing import RobustScaler
    result={};seen=np.zeros(len(y),int)
    for k,(train,test) in enumerate(folds):
        if np.intersect1d(train,test).size: raise ValueError('overlapping split')
        seen[test]+=1
        for scale,sc in [('Unscaled',None),('Standard',StandardScaler),('Robust',RobustScaler)]:
            for kind,m in [('ElasticNet',LogisticRegression(solver='saga',l1_ratio=.5,C=.5,max_iter=5000,tol=1e-6,random_state=seed+k)),('HistGB',booster(seed+k))]:
                model=m if sc is None else make_pipeline(sc(),m)
                key=scale+'_'+kind
                if key not in result: result[key]=np.full(len(y),np.nan)
                result[key][test]=model.fit(x[train],y[train]).predict_proba(x[test])[:,1]
    if not np.all(seen==1) or not all(np.isfinite(z).all() for z in result.values()): raise ValueError('incomplete OOF coverage')
    return result


def auc_contrasts(y, predictions):
    # Each sample is one verified recipient here. Stratified pairs bootstrap the same
    # held-out recipients across models. Half credit for score ties; no model refits.
    n1,n0=int((y==1).sum()),int((y==0).sum());rng=np.random.default_rng(SEED+19)
    w1=rng.multinomial(n1,np.full(n1,1/n1),size=10000);w0=rng.multinomial(n0,np.full(n0,1/n0),size=10000)
    auc,draw={},{}
    for name,p in predictions.items():
        dif=p[y==1,None]-p[y==0][None,:];u=(dif>0).astype(float)+.5*(dif==0)
        auc[name]=roc_auc_score(y,p);np.testing.assert_allclose(u.mean(),auc[name])
        draw[name]=((w1@u)*w0).sum(1)/(n1*n0)
    out={}
    for k,v in auc.items():
        ref='Unscaled_'+k.split('_')[1];delta=draw[k]-draw[ref]
        out[k]={'oof_auc':v,'ci95':np.quantile(draw[k],[.025,.975]).tolist(), 'delta_vs_unscaled_same_model':v-auc[ref], 'paired_delta_ci95':np.quantile(delta,[.025,.975]).tolist()}
    return out


def geo_extension(x,y,features,labels,audit,folds,phis,diff,corr,rng,baseline_pred):
    modes=['abs_signed_sum','total_magnitude'];z={};control={m:[] for m in modes}
    for _ in range(64):
        lab=rng.permutation(labels)
        for m in modes: control[m].append(mean_agreements([group_importance(p,lab,m) for p in phis],1))
    strength={}
    for m in modes:
        series=[group_importance(p,labels,m) for p in phis];strength[m]=np.mean(series,axis=0)
        tau=[v['tau'] for v in control[m] if v['tau'] is not None]
        z[m]={'observed':mean_agreements(series,1),'permuted':{'tau':np.mean(tau) if tau else None, 'tau_reference_quantiles_025_975':np.quantile(tau,[.025,.975]).tolist() if tau else None,
              'jaccard':np.mean([v['jaccard'] for v in control[m]]),'permutations':64,'defined_mean_taus':len(tau)}}
    per_group={}
    for k,g in enumerate(np.unique(labels)):
        a,b=[strength[m][k] for m in modes];per_group[g]={'abs_signed_sum':a,'total_magnitude':b,'fraction_canceled':1-a/b if b>0 else None}
    prediction=None
    if folds:
        pred=geo_predictions(x,y,folds,SEED);np.testing.assert_allclose(pred['Unscaled_HistGB'],baseline_pred,atol=1e-12)
        prediction=auc_contrasts(y,pred)
    return {**audit,'features_in_order':features,'panel_features':len(features),'class1_samples':int(y.sum()),'group_stability':z,'feature_stability':mean_agreements([abs(p).mean(0) for p in phis],3),
            'group_strength_and_cancellation':per_group,'max_additivity_error_raw_margin':max(diff),'median_within_vs_between_group_abs_spearman':np.median(corr,axis=0).tolist(),
            'folds_or_perturbations':len(phis),'oof_model_comparison':prediction,'scope':('Grouped five-fold OOF; concurrent diagnostic class only.' if folds else '57 specimens / 53 recipients; no verified patient crosswalk. Descriptive positive-weight perturbations of same specimens. No OOF performance.'),
            'scaling':'Same log1p prespecified panel and folds; scaling fit on training data only. ElasticNet logistic C=.5, l1_ratio=.5, saga, tol=1e-6; fixed HistGB as baseline. AUROC CIs and scale contrasts stratify 10000 paired held-out recipient resamples, conditional on fitted predictions.' if folds else None}


def geo_v2():
    return {'accessions':{acc:geo(acc,extended=True) for acc in ['GSE230858','GSE142667']},'interpretation':'Raw-margin TreeSHAP; mean |within-person sum| vs mean within-person sum of magnitudes, not squared energy. Same 64 size-preserving permutations in both controls. Coarse tau over 3 or 4 groups. Neither expression correlation nor attribution stability identifies pathway activation.'}


def geo(acc,extended=False):
    x,y,groups,features,labels,audit=geo_data(acc);names=list(dict.fromkeys(labels));folds=list(group_splits(groups,5,SEED)) if groups is not None else None;rng=np.random.default_rng(SEED);phis=[];corr=[];diff=[];yp=np.full(len(y),np.nan)
    for k in range(5 if folds else 12):
        if folds:tr,te=folds[k];w=np.ones(len(tr))
        else:tr=te=np.arange(len(y));w=rng.exponential(size=len(tr));w/=w.mean()
        model=booster(SEED+k).fit(x[tr],y[tr],sample_weight=w);phi,e=tree_phi(model,x[te]);phis.append(phi);diff.append(e)
        if folds:yp[te]=model.predict_proba(x[te])[:,1]
        within=[];between=[]
        for a,b in itertools.combinations(range(x.shape[1]),2):
            if np.ptp(x[tr,a])==0 or np.ptp(x[tr,b])==0:continue
            (within if labels[a]==labels[b] else between).append(abs(spearmanr(x[tr,a],x[tr,b]).statistic))
        corr.append([np.median(within),np.median(between)])
    if extended:
        return geo_extension(x,y,features,labels,audit,folds,phis,diff,corr,rng,yp)
    def grouped(ph,lab):return [np.abs(ph[:,lab==s].sum(1)).mean() for s in names]
    fstat=mean_agreements([abs(z).mean(0) for z in phis],3);gstat=mean_agreements([grouped(z,labels) for z in phis],1);rr=[]
    for k in range(64):
        permutation=rng.permutation(labels);rr.append(mean_agreements([grouped(z,permutation) for z in phis],1))
    good=[z['tau'] for z in rr if z['tau'] is not None];base={'tau':float(np.mean(good)) if good else None,'jaccard':float(np.mean([z['jaccard'] for z in rr])),'permutations':len(rr)}
    return {**audit,'endpoint':'pooled contemporaneous rejection phenotype vs study-specific comparator; not future risk','class1_samples':int(y.sum()),'analysis':'five-fold patient-title-grouped held-out TreeSHAP' if folds else 'descriptive full-cohort positive-weight fit perturbations; same profiles explained; no train/test evaluation because 53-person crosswalk unverified','folds_or_perturbations':len(phis),'oof_auc':float(roc_auc_score(y,yp)) if folds else None,'max_raw_margin_additivity_error':max(diff),'median_within_vs_between_group_abs_spearman':np.median(corr,axis=0).tolist(),'stability':{'features':fstat,'groups':gstat,'random_groups':base},'features_in_order':features,'mean_absolute_feature_attributions':np.mean([abs(z).mean(0) for z in phis],axis=0).tolist(),'group_names':names,'mean_abs_signed_group_attributions':np.mean([grouped(z,labels) for z in phis],axis=0).tolist(),'notes':'Prespecified nonoverlapping v1 annotations; group signed attributions before taking magnitude. Size-matched random label permutations are a comparator; fewer groups and ties can inflate apparent agreement. miRNA target-family annotations are not verified pathways active in these recipients.'}


def run(name):
    if name=='uae':return uae()
    if name in ('zenodo','zenodo_views'):return zenodo_schema(inspect_matrices=name=='zenodo_views')
    return geo({'geo230858':'GSE230858','geo142667':'GSE142667'}[name])
