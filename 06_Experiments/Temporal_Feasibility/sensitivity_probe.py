"""Post-primary stress checks; see Sensitivity_Addendum.md. No row-level outputs."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
# Load only our own previously written, immutable primary probe; never import from downloaded inputs.
spec=importlib.util.spec_from_file_location('public_probe', HERE/'molecular_profile_probe.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
SEED=20261129
NBOOT=10_000


def hellinger(x,y):
    assert x.shape==y.shape and np.all(x>=0) and np.all(y>=0)
    assert np.allclose(x.sum(axis=-1),1,rtol=0,atol=1e-12) and np.allclose(y.sum(axis=-1),1,rtol=0,atol=1e-12)
    return np.sqrt(.5*np.square(np.sqrt(x)-np.sqrt(y)).sum(axis=-1))


def summary(errors,baseline,draws,own_only):
    delta=errors-baseline; n=len(delta)
    assert delta.shape==(n,) and np.isfinite(delta).all()
    d={'mean':round(float(errors.mean()),8),'mean_delta_vs_carry':round(float(delta.mean()),8),
       'wins_ties_losses':[int((delta< -m.TIE_TOL).sum()),int((np.abs(delta)<=m.TIE_TOL).sum()),int((delta>m.TIE_TOL).sum())]}
    if own_only:
        lo,hi=np.quantile(delta[draws].mean(axis=1),[.025,.975]);d['paired_conditional_95_bootstrap']=[round(float(lo),8),round(float(hi),8)]
    return d


def run(path):
    x,t,a=m.read_public_views(m.retrieve(path));prev=json.loads((HERE/'molecular_results.json').read_text(encoding='utf-8-sig'))
    # Reproduce both all primary scores and the complete audit, including serialized numeric day keys.
    assert json.loads(json.dumps(a))==prev['audit'] and m.scores(x,t)==prev['scores']
    n=len(x); w=(t[1]-t[0])/(t[2]-t[0]); ratio=(t[2]-t[1])/(t[1]-t[0]); assert 0<w<1 and ratio>0
    rng=np.random.default_rng(SEED);draws=rng.integers(0,n,size=(NBOOT,n));out={}
    for metric,loss in [('TV',m.tv),('Hellinger',hellinger)]:
        middle=loss(x[:,0],x[:,1]);last=loss(x[:,1],x[:,2]);correct=loss((1-w)*x[:,0]+w*x[:,2],x[:,1]);wrong=[]
        for i in range(n):
            B=(1-w)*x[i,0]+w*x[np.arange(n)!=i,2];true=np.broadcast_to(x[i,1],B.shape);wrong.append(loss(B,true).mean())
        wrong=np.array(wrong);a1=(x[:,0]+x[:,1])/2;slope=m.shift(x[:,1],(x[:,1]-x[:,0])*ratio)
        out[metric]={'middle_carry_mean':round(float(middle.mean()),8),'last_carry_mean':round(float(last.mean()),8),
          'middle_true_two_sided':summary(correct,middle,draws,True),'middle_other_person_future':summary(wrong,middle,draws,False),
          'mean_delta_true_vs_other_future':round(float((correct-wrong).mean()),8),
          'last_past_average':summary(loss(a1,x[:,2]),last,draws,True),'last_extrapolate':summary(loss(slope,x[:,2]),last,draws,True)}
    return {'primary_exactly_reproduced':True,'n_people':n,'bootstrap_draws':NBOOT,'seed':SEED,'post_hoc':True,'metrics':out}


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--local-public-xlsx',type=Path);args=a.parse_args()
    basis=np.eye(2);assert abs(hellinger(basis[0],basis[1])-1)<1e-12 and hellinger(basis[0],basis[0])==0;m.checks()
    print(json.dumps(run(args.local_public_xlsx),sort_keys=True,allow_nan=False))
