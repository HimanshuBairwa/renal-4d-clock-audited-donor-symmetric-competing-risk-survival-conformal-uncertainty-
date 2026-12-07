"""Bounded partial identification. Clinical interpretations require an independently validated H.
LP solves affine objectives to solver tolerance, not arbitrary nonlinear objectives.
"""
import itertools
import numpy as np
from scipy.optimize import linprog
from scipy.special import expit


class Polytope:
    def __init__(self,H,y,delta,bounds):
        self.H=np.atleast_2d(np.array(H,float));self.y=np.asarray(y,float);self.d=np.broadcast_to(np.asarray(delta,float),self.y.shape);self.box=np.asarray(bounds,float)
        if self.H.shape!=(len(self.y),len(self.box)) or self.box.shape!=(len(self.box),2) or not all(np.isfinite(x).all() for x in [self.H,self.y,self.d,self.box]) or np.any(self.d<0) or np.any(self.box[:,0]>self.box[:,1]):raise ValueError('invalid bounded measurement model')
        self.A=np.vstack([self.H,-self.H]);self.b=np.r_[self.y+self.d,-self.y+self.d]
    def _lp(self,c,box=None):
        r=linprog(c,A_ub=self.A,b_ub=self.b,bounds=self.box if box is None else box,method='highs');
        if r.status==2:return None
        if not r.success:raise RuntimeError('LP failed: '+r.message)
        return r
    def linear(self,c):
        c=np.asarray(c,float);a=self._lp(c);b=self._lp(-c)
        if a is None or b is None:raise ValueError('empty feasible set')
        return [float(a.fun),float(-b.fun)]
    def logistic(self,c,intercept):return expit(np.array(self.linear(c))+intercept).tolist()
    def observe(self,h,y,delta):return Polytope(np.vstack([self.H,h]),np.r_[self.y,y],np.r_[self.d,delta],self.box)
    def tree_risk(self,model,class_index=1,max_states=100_000):
        """Enumerate attainable leaves with LP feasibility, including strict right branches.

        Standard finite numeric threshold trees or equally weighted RF/ExtraTrees only.
        Real-coordinate threshold semantics; no preprocessing or hidden calibrator implied.
        Fails explicitly on a budget/ambiguous sub-tolerance strict-boundary case.
        """
        if hasattr(model,'tree_'): trees=[model]
        elif type(model).__name__ in ('RandomForestClassifier','RandomForestRegressor','ExtraTreesClassifier','ExtraTreesRegressor'):trees=list(model.estimators_)
        else:raise ValueError('unsupported tree aggregation; supply a valid functional certificate')
        n=self.H.shape[1];values=[];calls=0
        def feasible(box,right):
            nonlocal calls
            calls+=1
            if calls>max_states:raise ValueError('tree intersection budget exceeded; no exact bound reported')
            if np.any(box[:,0]>box[:,1]):return False
            if not right:return self._lp(np.zeros(n),box) is not None
            # All strict inequalities must admit a common positive slack. Equality belongs on the left.
            C=np.c_[self.A,np.zeros(len(self.b))];v=self.b.copy();add=np.zeros((len(right),n+1));rhs=[]
            for k,(j,t) in enumerate(right):add[k,j]=-1;add[k,-1]=1;rhs.append(-t)
            res=linprog(np.r_[np.zeros(n),-1.],A_ub=np.r_[C,add],b_ub=np.r_[v,rhs],bounds=[*box,(0,1)],method='highs')
            if res.status==2:return False
            if not res.success:raise RuntimeError(res.message)
            slack=res.x[-1]
            if 0<slack<1e-9:raise ValueError('strict boundary below solver resolution')
            return slack>0
        def walk(ti,node,box,right,prior):
            if not feasible(box,right):return
            t=trees[ti].tree_;l,r=t.children_left[node],t.children_right[node]
            if l==r:
                v=np.asarray(t.value[node]).reshape(-1);score=v[class_index]/v.sum() if hasattr(trees[ti],'classes_') else float(v[0]);total=prior+score
                if ti+1==len(trees):values.append(total/len(trees))
                else:walk(ti+1,0,box,right,total)
                return
            j,threshold=int(t.feature[node]),float(t.threshold[node]);left=box.copy();left[j,1]=min(left[j,1],threshold);walk(ti,l,left,right,prior);rr=box.copy();rr[j,0]=max(rr[j,0],threshold);walk(ti,r,rr,[*right,(j,threshold)],prior)
        walk(0,0,self.box.copy(),[],0.)
        if not values:raise ValueError('no feasible tree leaf')
        return [float(min(values)),float(max(values))]

    def functional(self,f,lipschitz,tol,max_nodes):
        """Certified outer extrema given a USER-VALIDATED global L in infinity norm; witnesses are inner extrema."""
        if lipschitz is None or not np.isfinite(lipschitz) or lipschitz<0 or tol<=0 or max_nodes<1:raise ValueError('finite valid Lipschitz certificate and budget required; no generic exact LP for black boxes')
        n=len(self.box);limits=np.array([self.linear(e) for e in np.eye(n)]);witness=[]
        def cell(box):
            r=self._lp(np.zeros(n),box)
            if r is None:return None
            value=float(f(r.x));
            if not np.isfinite(value):raise ValueError('nonfinite functional')
            witness.append(value);rad=np.maximum(r.x-box[:,0],box[:,1]-r.x).max();return (box,value-lipschitz*rad,value+lipschitz*rad)
        cells=[cell(limits)];used=1
        while used+2<=max_nodes:
            wl,wh=min(witness),max(witness);scores=[max(wl-a,b-wh) for _,a,b in cells];j=int(np.argmax(scores))
            if scores[j]<=tol:break
            box,_,_=cells.pop(j);axis=int(np.argmax(box[:,1]-box[:,0]));mid=box[axis].mean();a,b=box.copy(),box.copy();a[axis,1]=mid;b[axis,0]=mid
            for piece in (a,b):
                item=cell(piece)
                if item is not None:cells.append(item)
            used+=2
        outer=[min(a for _,a,_ in cells),max(b for _,_,b in cells)];inner=[min(witness),max(witness)]
        return {'outer':outer,'witness':inner,'converged':max(inner[0]-outer[0],outer[1]-inner[1])<=tol,'lp_node_budget_used':used}


def rank_assays(poly,states,weights,risk,candidates,contrast,step,score_weights=(.5,.5)):
    """Expected Brier information plus contrast-width shrinkage under an EXPLICIT prior.

    risk maps rows to Bernoulli probabilities; no sampling probabilities are inferred
    from a bounding set. Observation law: deterministic nearest-bin measurement,
    bin width `step`. States supply expectation weights; LP intervals remain continuous.
    Supply a different prior/measurement matrix for a different design question.
    """
    z,w=np.asarray(states,float),np.asarray(weights,float);sw=np.asarray(score_weights,float)
    if z.ndim!=2 or z.shape[1]!=len(poly.box) or w.shape!=(len(z),) or not np.isfinite(z).all() or not np.isfinite(w).all() or w.min()<0 or w.sum()<=0 or step<=0 or sw.shape!=(2,) or np.any(sw<0) or not np.isclose(sw.sum(),1):raise ValueError('invalid assay prior or utility')
    if np.any(z<poly.box[:,0]-1e-9) or np.any(z>poly.box[:,1]+1e-9) or np.any(abs(z@poly.H.T-poly.y)>poly.d+1e-9):raise ValueError('design prior not supported on feasible set')
    w=w/w.sum();p=np.asarray(risk(z),float)
    if p.shape!=(len(z),) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('risk must supply one probability per prior state')
    mean=w@p;var=w@((p-mean)**2);width=np.diff(poly.linear(contrast)).item();out={}
    for name,row in candidates.items():
        h=np.asarray(row,float);bins=np.floor(z@h/step+.5+1e-10).astype(int);gain=post=resolved=0.
        for b in np.unique(bins):
            m=bins==b;mass=w[m].sum()
            if not mass:continue
            low,high=poly.observe(h,b*step,step/2+1e-10).linear(contrast);post+=mass*(high-low);resolved+=mass*((low>1e-8) or (high< -1e-8));gain+=mass*(w[m]@p[m]/mass-mean)**2
        reduction=width-post;out[name]={'expected_brier_gain':float(gain),'width_reduction':float(reduction),'resolved_fraction':float(resolved),'score':float(sw[0]*(gain/var if var>1e-15 else 0)+sw[1]*(reduction/width if width>1e-15 else 0))}
    return out


def bound_model(poly,model,*,lipschitz=None,tol=.01,max_nodes=10000):
    """Bounds on the exact supplied model scale; arbitrary opaque predictors need a certificate."""
    if hasattr(model,'coef_') and hasattr(model,'intercept_'):
        c=np.asarray(model.coef_);inter=np.asarray(model.intercept_).reshape(-1)
        if c.size!=len(poly.box) or len(inter)!=1:raise ValueError('only scalar affine logits/scores supported')
        if type(model).__name__=='LogisticRegression':return {'type':'monotone affine logit','outer':poly.logistic(c.ravel(),float(inter[0]))}
        if type(model).__name__ in ('Ridge','LinearRegression','Lasso','ElasticNet'):
            return {'type':'affine score (not necessarily probability)','outer':(np.array(poly.linear(c.ravel()))+inter[0]).tolist()}
    if hasattr(model,'tree_') or type(model).__name__.startswith(('RandomForest','ExtraTrees')):return {'type':'feasible threshold leaves','outer':poly.tree_risk(model,max_states=max_nodes)}
    if callable(model):return poly.functional(model,lipschitz,tol,max_nodes)
    raise ValueError('Pass the actual scalar prediction wrapper and a verified Lipschitz bound; arbitrary models cannot be optimized exactly by linprog.')


def design_experiment():
    """Finite design prior (not a fabricated patient training set); Brier gain via total variance."""
    H=np.array([[1,1,0,0],[1,1,1,0],[0,0,0,1.]])
    P=Polytope(H,[1,1.4,.2],0,[(0,1)]*4);d=np.array([1,-1,0,0.]);grid=np.linspace(0,1,201);Z=np.c_[grid,1-grid,np.full_like(grid,.4),np.full_like(grid,.2)];assert np.allclose(Z@H.T,P.y);base=np.diff(P.linear(d)).item();risk=expit(Z@d*2);invariant=np.array([1,1,.5,.25]);step=.1
    candidates={'ideal_C1q_C4d_contrast':[1,0,0,0],'ideal_MASP2':[0,1,0,0],'ideal_Bb':[0,0,1,0],'C1q_10pct_lectin_crossresponse':[1,.1,0,0],'duplicate_common_C3':[1,1,1,0]};out={}
    for name,h in candidates.items():
        bins=np.floor((Z@h)/step+.5+1e-10).astype(int);width=reso=gain=0.
        for b in np.unique(bins):
            mask=bins==b;w=mask.mean();a,c=P.observe(h,b*step,step/2+1e-10).linear(d);width+=w*(c-a);reso+=w*((a>1e-8) or (c< -1e-8));gain+=w*(risk[mask].mean()-risk.mean())**2
        out[name]={'assumed_response':h,'expected_posterior_width':width,'expected_width_drop':base-width,'strict_sign_resolved_prior_mass':reso,'Brier_gain_contrast_sensitive_design_risk':gain,'Brier_gain_invariant_risk':0.,'equal_weight_score':.5*((base-width)/base+gain/risk.var())}
    general=rank_assays(P,Z,np.ones(len(Z)),lambda z:expit(2*(z@d)),candidates,d,step)
    for name,z in general.items():np.testing.assert_allclose([z['expected_brier_gain'],z['width_reduction'],z['resolved_fraction']],[out[name]['Brier_gain_contrast_sensitive_design_risk'],out[name]['expected_width_drop'],out[name]['strict_sign_resolved_prior_mass']],atol=1e-8)
    return {'interpretation':'Analytical instrument design example, not clinical training or real assay sensitivity. Uniform 201-point C prior; L=1-C; A=.4; T=.2; quantized readings step .1; equal unit costs; gain=Var(E[p|bin]); risk=expit(2(C-L)). Ties not physiological preferences. Width is for continuous polytope.','prior_width':base,'prior_variance':float(risk.var()),'invariant_logistic_bounds':P.logistic(invariant,0),'ambiguous_logistic_bounds':P.logistic(2*d,0),'rank':int(np.linalg.matrix_rank(H)),'LP_tolerance':'SciPy HiGHS default; resolution margin 1e-8','assays':out,'ranking':sorted(out,key=lambda k:-round(out[k]['equal_weight_score'],10))}


def proxy_benchmark(dev,test,seed):
    """Bootstrap real endpoint labels; duplicate the same measured input. No invented patients or assay activities."""
    from sklearn.linear_model import LogisticRegression,Ridge
    from sklearn.tree import DecisionTreeClassifier
    import shap
    from calibration import ipcw
    train=dev.dropna(subset=['creat']).sort_values(['pt','s']).drop_duplicates('pt');val=test.dropna(subset=['creat']).sort_values(['pt','s']).drop_duplicates('pt')
    y,w=ipcw(train.duration,train.cause,365,train.duration,train.cause);ok=w>0;t=np.log(train.creat.to_numpy())[ok];y=y[ok];w=w[ok];mu,sd=t.mean(),t.std();t=(t-mu)/sd;s=(np.log(val.creat.to_numpy()[:256])-mu)/sd;X=np.c_[t,t];V=np.c_[s,s];rng=np.random.default_rng(seed);coeff=[];ridge=[];shares=[];pred=[];group=[];errors=[]
    for b in range(32):
        k=rng.integers(0,len(y),size=len(y));lr=LogisticRegression(C=.5,max_iter=300).fit(X[k],y[k],sample_weight=w[k]);rg=Ridge(alpha=1.).fit(X[k],y[k],sample_weight=w[k]);tree=DecisionTreeClassifier(max_depth=3,min_samples_leaf=100,random_state=seed+b).fit(X[k],y[k],sample_weight=w[k]);ex=shap.TreeExplainer(tree,feature_perturbation='tree_path_dependent');phi=np.asarray(ex.shap_values(V,check_additivity=False))[:,:,1];score=tree.predict_proba(V)[:,1];errors.append(np.max(np.abs(ex.expected_value[1]+phi.sum(1)-score)));imp=np.abs(phi).mean(0);shares.append(imp[0]/max(imp.sum(),1e-15));group.append(phi.sum(1));pred.append(lr.predict_proba(V)[:,1]);coeff.append(lr.coef_[0]);ridge.append(rg.coef_)
    if max(errors)>1e-6:raise ValueError('TreeSHAP additivity failed')
    co=np.array(coeff);r=np.array(ridge);beta=co.mean(0).sum();p=Polytope([[1,1]],[1],0,[(0,1)]*2)
    return {'scope':'Real thoracic horizon labels, duplicate standardized log-creatinine predictors. Logistic and linear ridge are symmetric. Tree output is a probability; bootstrap spread is not within-polytope uncertainty. Geometry example below lifts the observed proxy sum into two bounded coordinates; not measured classical/lectin scores.','n_training_known':len(y),'n_eval':len(V),'bootstrap':32,'logistic_max_abs_duplicate_coefficient_difference':float(abs(co[:,0]-co[:,1]).max()),'ridge_max_abs_duplicate_coefficient_difference':float(abs(r[:,0]-r[:,1]).max()),'logistic_coefficient_SD':co.std(0).tolist(),'median_within_case_SD_logistic_probability':float(np.median(np.std(pred,axis=0))),'treeSHAP_duplicate1_absolute_share_range':[float(min(shares)),float(max(shares))],'treeSHAP_duplicate1_share_SD':float(np.std(shares)),'median_SD_grouped_tree_attribution':float(np.median(np.std(group,axis=0))),'max_tree_additivity_error':float(max(errors)),'rowspace_logit_width_at_unit_sum':float(np.diff(p.linear([beta,beta])).item()),'contrast_width_at_unit_sum':float(np.diff(p.linear([1,-1])).item())}
