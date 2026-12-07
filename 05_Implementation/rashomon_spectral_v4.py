"""Ridge Hessian geometry in row space; the orthogonal complement retains its ridge variance."""
import gc,itertools
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.stats import kendalltau
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from calibration import fit_calibrator
from cohort_audit import group_splits
from metrics_v4 import comparison
from v3_math import SEED
from geo_full_v4 import full_data

GRID=tuple((c,r) for c in (.03,.3,3.) for r in (0.,.5,1.));FAMILIES={'ridge':0.,'elastic':.5,'L1':1.};EPS=.01


class Screen:
    def __init__(self,x,y,k):
        x=np.asarray(x,float);y=np.asarray(y,float);mean=x.mean(0);sd=x.std(0);sd[sd<1e-12]=1.;score=np.abs((y-y.mean())@x)/sd;self.ids=np.sort(np.argsort(-score,kind='stable')[:k]) if k<x.shape[1] else np.arange(x.shape[1]);self.mean=mean[self.ids];self.sd=sd[self.ids]
    def transform(self,x):return (np.asarray(x)[:,self.ids]-self.mean)/self.sd


class Fisher:
    def __init__(self,x,p,lam):
        x=np.asarray(x,float);p=np.asarray(p,float)
        if lam<=0 or len(p)!=len(x) or np.any((p<0)|(p>1)):raise ValueError('invalid curvature')
        self.lam=lam;self.d=x.shape[1];_,s,self.V=np.linalg.svd(x*np.sqrt(p*(1-p)/len(x))[:,None],full_matrices=False);self.s2=s*s
    def apply_inv(self,d):
        v=np.asarray(d,float);return (v-((v@self.V.T)*(self.s2/(self.lam+self.s2)))@self.V)/self.lam
    def width(self,d,eps):
        v=np.asarray(d,float);return 2*np.sqrt(2*eps*np.maximum(0,(self.apply_inv(v)*v).sum(axis=-1)))
    def witness(self,d,eps):
        v=self.apply_inv(d);norm=np.sqrt(np.maximum(0,(v*d).sum(axis=-1,keepdims=True)));return np.divide(np.sqrt(2*eps)*v,norm,out=np.zeros_like(v),where=norm>0)
    def energy(self,d):return .5*((d@self.V.T)**2@self.s2+self.lam*np.sum(d*d,axis=-1))
    def lead(self):
        r=int(np.sum(self.s2>max(1.,self.s2[0])*1e-12));k=min(8,r)
        while k<r and np.isclose(self.s2[k],self.s2[k-1],rtol=1e-9,atol=1e-12):k+=1
        return self.V[:k]


def corr_groups(x,threshold):
    z=np.asarray(x)-np.mean(x,axis=0);n=np.linalg.norm(z,axis=0);z=z/np.where(n>0,n,1.);return connected_components(np.abs(z.T@z)>=threshold,directed=False)[1]


def model_fit(x,y,key,weight=None):
    c,r=key;m=LogisticRegression(C=c,l1_ratio=r,solver='saga' if r else 'lbfgs',random_state=SEED,tol=1e-6,max_iter=16000);return m.fit(x,y,sample_weight=weight)


def selected(a,ids):return ids[int(np.argmax(a[ids]))]


def agreement(importance):
    tau=[];jac=[];d=importance.shape[1];k=min(10,max(1,d//3));tol=1e-12
    for a,b in itertools.combinations(importance,2):
        if np.ptp(a)>tol and np.ptp(b)>tol:tau.append(kendalltau(a,b).statistic)
        ai=a>=np.sort(a)[-k]-tol;bi=b>=np.sort(b)[-k]-tol;jac.append((ai&bi).sum()/(ai|bi).sum())
    return {'tau':float(np.mean(tau)) if tau else None,'jaccard':float(np.mean(jac)) if jac else None,'defined_tau_pairs':len(tau),'pairs':len(jac)}


def groups_importance(raw,lab):
    order=np.argsort(lab,kind='stable');cut=np.r_[0,1+np.flatnonzero(np.diff(lab[order]))];return np.abs(np.add.reduceat(raw[:,:,order],cut,axis=2)).mean(1)


def stability(v,B,F,clusters,rng):
    raw=v[None,:,:]*B[:,None,:];Q=F.lead();xproj=(v@Q.T)@Q;bproj=(B@Q.T)@Q;lead=xproj[None,:,:]*bproj[:,None,:];trail=(v-xproj)[None,:,:]*(B-bproj)[:,None,:];axes=(v@Q.T)[None,:,:]*(B@Q.T)[:,None,:];groups=np.cumsum(np.r_[0,~np.isclose(np.diff(F.s2[:len(Q)]),0,atol=1e-10,rtol=0)]);order=np.flatnonzero(np.r_[True,np.diff(groups)!=0]);agg=np.add.reduceat(axes,order,axis=2);blocks=np.concatenate([agg,trail.sum(2,keepdims=True)],axis=2) if len(Q)<v.shape[1] else agg
    out={k:agreement(np.abs(z).mean(1)) for k,z in [('single',raw),('leading_projected_features',lead),('trailing_projected_features',trail),('spectral_blocks',blocks)]};out['correlation_clusters']=agreement(groups_importance(raw,clusters));controls={'leading_projected_features':[],'correlation_clusters':[]}
    for _ in range(64):
        c=rng.permutation(clusters);controls['correlation_clusters'].append(agreement(groups_importance(raw,c)));u=np.linalg.qr(rng.normal(size=(v.shape[1],len(Q))),mode='reduced')[0];x=(v@u)@u.T;b=(B@u)@u.T;controls['leading_projected_features'].append(agreement(np.abs(x[None,:,:]*b[:,None,:]).mean(1)))
    for k,reps in controls.items():
        for metric in ('jaccard','tau'):
            a=[z[metric] for z in reps if z[metric] is not None];obs=out[k][metric];out[k]['null_'+metric]={'mean':np.mean(a) if a else None,'upper_rank':(1+np.sum(np.asarray(a)>=obs-1e-12))/(1+len(a)) if a and obs is not None else None,'defined':len(a)}
    return out


def geometry(x,v,y,models,near,ridge,rng,perturbations):
    ref=models[ridge];b0=ref.coef_[0];F=Fisher(x,ref.predict_proba(x)[:,1],1/(len(x)*GRID[ridge][0]));bb=np.stack([models[i].coef_[0] for i in near]);pp=np.stack([models[i].predict_proba(v)[:,1] for i in near]);v=v-x.mean(0);budget=F.energy(bb-b0);inside=budget<=EPS+1e-12;h=F.width(v,EPS);b=F.witness(v,EPS);att=2*np.sum(v*b,axis=1);diff=abs(h-att);spread=np.ptp(bb@v.T,axis=0);us=np.ptp(bb[inside]@v.T,axis=0) if inside.any() else None
    if us is not None and np.any(us>h+1e-9):raise ArithmeticError('contained logits exceeded quadratic support')
    cl=corr_groups(x,.55);Q=F.lead();eig=F.lam+F.s2;mine=F.lam if len(eig)<F.d else eig[-1];cor=[np.corrcoef(a,b)[0,1] for a,b in itertools.combinations(pp,2) if a.std()>1e-12 and b.std()>1e-12];diag=(1-np.sum(F.V**2*(F.s2/(F.lam+F.s2))[:,None],axis=0))/F.lam;feature=2*np.sqrt(2*EPS)*abs(v)*np.sqrt(np.maximum(0,diag));ef=np.ptp(v[None,:,:]*bb[:,None,:],axis=0)
    cert={};leading=(v@Q.T)@Q
    for k,d in [('prediction',v),('leading',leading),('trailing',v-leading),('first_training_cluster',v*(cl==cl[0]))]:
        w=F.width(d,EPS);wi=F.witness(d,EPS);cert[k]={'analytic_mean':w.mean(),'witness_mean':(2*(d*wi).sum(1)).mean(),'candidate_mean':np.ptp(bb@d.T,axis=0).mean(),'contained_candidate_mean':np.ptp(bb[inside]@d.T,axis=0).mean() if inside.any() else None,'max_attainment_error':np.max(np.abs(w-2*(d*wi).sum(1)))}
    z={'near_models':len(bb),'inside_quadratic_budget':int(inside.sum()),'condition_H':eig[0]/mine,'score_correlation':np.mean(cor) if cor else None,'probability_spread':np.ptp(pp,axis=0).mean(),'finite_logit_spread':spread.mean(),'ellipsoid_width':h.mean(),'witness_max_error':diff.max(),'witness_energy_error':np.max(np.abs(F.energy(b)-EPS)),'largest_feature_certificate_mean':feature.max(1).mean(),'largest_feature_candidate_mean':ef.max(1).mean(),'unit_leading_width':2*np.sqrt(2*EPS/eig[0]),'unit_trailing_width':2*np.sqrt(2*EPS/mine),'max_eigen_scaling_error':np.max(abs(F.width(F.V,EPS)*np.sqrt(eig)-2*np.sqrt(2*EPS))),'certificates':cert,'stability':stability(v,bb,F,cl,rng),'cluster_count':int(cl.max()+1)}
    if perturbations:
        bp=[]
        for _ in range(8):
            weights=rng.exponential(size=len(y));m=model_fit(x,y,GRID[ridge],weights/weights.mean());bp.append(m.coef_[0])
        z['positive_weight_perturbation_stability']=stability(v,np.array(bp),F,cl,rng)
    return z


def nested(x,y,g,k,descriptive):
    n=len(y);oof={m:np.full(n,np.nan) for m in [*FAMILIES,'selected']};foldout=[];choices=[]
    for f,(tr,te) in enumerate(group_splits(g,5,SEED)):
        yt=y[tr];inside=np.empty((len(GRID),len(tr)));rng=np.random.default_rng(SEED+f)
        for a,b in group_splits(g[tr],4,SEED+f+1):
            s=Screen(x[tr[a]],yt[a],k);u,v=s.transform(x[tr[a]]),s.transform(x[tr[b]])
            for j,key in enumerate(GRID):inside[j,b]=model_fit(u,yt[a],key).predict_proba(v)[:,1]
            del u,v,s;gc.collect()
        auc=np.array([roc_auc_score(yt,z) for z in inside]);winners={m:selected(auc,[i for i,key in enumerate(GRID) if key[1]==ratio]) for m,ratio in FAMILIES.items()};winners['selected']=int(np.argmax(auc));near=np.flatnonzero(auc>=auc.max()-.02-1e-12);s=Screen(x[tr],yt,k);u=s.transform(x[tr]);v=s.transform(x[te]);models=[model_fit(u,yt,key) for key in GRID];choices.append({m:GRID[j] for m,j in winners.items()});
        if not descriptive:
            for m,j in winners.items():oof[m][te]=fit_calibrator(inside[j],yt,np.ones(len(yt)),'platt')(models[j].predict_proba(v)[:,1])
        foldout.append(geometry(u,v,yt,models,near,winners['ridge'],rng,descriptive));del models,s,inside,u,v;gc.collect()
    return {'folds':foldout,'selected':choices,'input_features':x.shape[1],'fit_features':k,'specimens':n},oof


def run():
    x,y,g,panel,source=full_data('GSE230858');series={};pred={}
    for name,v in [('nine',x[:,panel]),('full',x)]:
        series[name],oo=nested(v,y,g,v.shape[1],False);pred.update({name+'_'+k:a for k,a in oo.items()});del oo;gc.collect()
    perf=comparison(pred,y,np.ones(len(y)),g,'nine_selected',2000,True);del x,v,g,y;gc.collect();x,y,_,_,rna=full_data('GSE142667');series['RNA_screened'],_=nested(x,y,np.arange(len(y)),128,True);del x,y;gc.collect();return {'seed':SEED,'series':series,'performance':perf,'miRNA_source':source,'RNA_source':rna,'scope':'Grouped 5x4 miRNA assessment; RNA specimen partitions and positive-weight perturbations are descriptive only (no verified repeat-patient crosswalk). Candidate selection uses inner AUROC slack .02, not ridge loss. Exact antipodes apply to the quadratic mean-loss Hessian ellipsoid with fixed intercept, epsilon .01; no finite-ensemble or nonlinear-loss equality is assumed.'}
