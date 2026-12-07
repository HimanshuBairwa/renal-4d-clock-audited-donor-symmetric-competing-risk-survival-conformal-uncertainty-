"""Inhomogeneous clock. All inner training edges are scored; no full grid x edge x feature cube."""
from collections import Counter
from itertools import product
import numpy as np
import pandas as pd
from numba import njit
from riemannian_ou import edges,read_workbook,nominal,week_index
from compositional_v2 import RATES
from v3_math import SEED,arc,power_path,fraction,mean_ci,conformal_radius,coverage_stats

THETA=(0.,.02,.05,.10); KAPPA=(0.,.4,.7,1.,1.5,2.,2.5,3.); T0=(.5,1.,2.,5.)
GRID=np.asarray(list(product(THETA,KAPPA,T0)),float);GAMMA=(.25,.5,.65,.85,1.)
METHODS=('LOCF','v2','FR_TV','FR_H2','Power_TV','Power_H2')


@njit(cache=False)
def grid_losses(x,a,y,f):
    """Exact positive part sweep for TV along a great circle. Inputs are unit roots.

    Each feature's superlevel set on the arc is an interval. Add its cosine/sine
    polynomial to just that interval of sorted query fractions via difference arrays.
    This is exact up to floating point, not interpolation of a table of losses.
    """
    phi=2*np.arcsin(min(1.,np.linalg.norm(x-a)/2));m=len(f);xy=np.dot(x,y)
    if phi<1e-13:
        return np.full(m,.5*np.abs(x*x-y*y).sum()),np.full(m,max(0.,1-xy))
    e=(a-np.cos(phi)*x)/np.sin(phi);ordr=np.argsort(f);s=f[ordr]*phi;u=np.zeros((3,m+1))
    for k in range(len(x)):
        amp=np.hypot(x[k],e[k]);target=y[k]
        if amp<=target:continue
        center=np.arctan2(e[k],x[k]);hw=np.arccos(min(1.,target/amp));l=np.searchsorted(s,center-hw);r=np.searchsorted(s,center+hw,'right')
        if l>=r:continue
        xx=x[k]*x[k];ee=e[k]*e[k];coeff=(.5*(xx+ee)-target*target,.5*(xx-ee),x[k]*e[k])
        for j in range(3):u[j,l]+=coeff[j];u[j,r]-=coeff[j]
    for j in range(3):u[j]=np.cumsum(u[j]);
    tv=np.empty(m);h2=np.empty(m);ey=np.dot(e,y)
    for j in range(m):
        tv[ordr[j]]=max(0.,u[0,j]+u[1,j]*np.cos(2*s[j])+u[2,j]*np.sin(2*s[j]));h2[ordr[j]]=max(0.,1-xy*np.cos(s[j])-ey*np.sin(s[j]))
    return tv,h2


def _weights(g):
    _,c,n=np.unique(g,return_inverse=True,return_counts=True);return 1./(len(n)*n[c])


def _anchor_atlas(p,who,t,inner):
    r=np.sqrt(p);out={}
    for day in np.unique(t):
        ids=np.flatnonzero(t==day)
        if len(np.unique(who[ids]))!=len(ids):raise ValueError('multiple profiles at a recipient-day')
        if inner:
            for j in ids:
                if len(ids)>1:
                    v=r[ids[ids!=j]].sum(0);out[j]=v/np.linalg.norm(v)
        else:
            v=r[ids].sum(0);out[day]=v/np.linalg.norm(v)
    return out


def train_selector(p,who,t):
    """Receives physically isolated training rows. The inner atlas excludes each scoring recipient."""
    if min(t)<0 or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1.,atol=1e-10,rtol=0):raise ValueError('invalid training profiles')
    ed,_=edges(who,t);i,j=ed.T;dt=t[j]-t[i];w=_weights(who[i]);r=np.sqrt(p);atlas=_anchor_atlas(p,who,t,True)
    fractions={};v2f={};loss=np.zeros((len(GRID),2));v2rows=np.empty((len(ed),len(RATES)))
    for z,(a,b) in enumerate(ed):
        key=(t[a],t[b]);
        if key not in fractions:
            fractions[key]=fraction(*key,*GRID.T);v2f[key]=-np.expm1(-RATES*(key[1]-key[0]))
        # Include v2 fractions in the same spherical sweep; choose each v2 rate by its original H2 objective.
        fv=np.r_[fractions[key],v2f[key]];tv,h2=grid_losses(r[a],atlas.get(b,r[a]),r[b],fv)
        loss[:,0]+=w[z]*tv[:len(GRID)];loss[:,1]+=w[z]*h2[:len(GRID)];v2rows[z]=h2[len(GRID):]
    selected={}
    for metric,k in [('TV',0),('H2',1)]:
        pick=int(np.argmin(loss[:,k]));par=GRID[pick];gg=np.zeros(len(GAMMA));ff=fraction(t[i],t[j],*par)
        for begin in range(0,len(ed),32):
            sl=slice(begin,begin+32);a,b=i[sl],j[sl];anc=np.array([atlas.get(v,r[u]) for u,v in zip(a,b)])**2;f=ff[sl,None]
            for m,gamma in enumerate(GAMMA):
                v=((1-f)*p[a]**gamma+f*anc**gamma)**(1/gamma);v/=v.sum(1,keepdims=True)
                d=.5*np.abs(v-p[b]).sum(1) if k==0 else np.maximum(0,1-(np.sqrt(v)*r[b]).sum(1));gg[m]+=w[sl]@d
        selected[metric]={'index':pick,'gamma':GAMMA[int(np.argmin(gg))]}
    pooled=RATES[np.argmin(w@v2rows)];selected['v2']=[]
    for mask in (dt<=3,dt>3):selected['v2'].append(float(RATES[np.argmin(_weights(who[i[mask]])@v2rows[mask])]) if mask.any() else float(pooled))
    return selected,loss


def _loss_rows(p,who,t,atlas,sel):
    ed,adj=edges(who,t);rows=[]
    for z,(i,j) in enumerate(ed):
        dt=t[j]-t[i];anc=atlas[t[j]]**2 if t[j] in atlas else p[i];th=sel['v2'][int(dt>3)]
        pred={'LOCF':p[i],'v2':arc(p[i],anc,-np.expm1(-dt*th))}
        for metric in ('TV','H2'):
            s=sel[metric];f=fraction(t[i],t[j],*GRID[s['index']]);pred['FR_'+metric]=arc(p[i],anc,f);pred['Power_'+metric]=power_path(p[i],anc,f,s['gamma'])
        row={'who':who[i],'adjacent':bool(adj[z]),'short':dt<=3,'from':t[i],'to':t[j]}
        for k,v in pred.items():
            row[k+'_TV']=float(abs(v-p[j]).sum()/2);row[k+'_Hellinger']=float(np.linalg.norm(np.sqrt(v)-np.sqrt(p[j]))/np.sqrt(2))
        rows.append(row)
    return pd.DataFrame(rows)


def _benchmark(rows):
    cols=[m+'_'+d for m in METHODS for d in ('TV','Hellinger')];g=rows.groupby('who',sort=True)[cols].mean();out={'people':len(g),'pairs':len(rows),'methods':{}}
    if len(g)<2:return out
    for m in METHODS:
        out['methods'][m]={}
        for d in ('TV','Hellinger'):
            a=g[m+'_'+d].to_numpy();out['methods'][m][d]={'loss':mean_ci(a),'minus_LOCF':mean_ci(a-g['LOCF_'+d].to_numpy()),'minus_v2':mean_ci(a-g['v2_'+d].to_numpy())}
    return out


def point_and_regions(p,who,t,named):
    recipients=np.unique(who);parts=[];hist={k:Counter() for k in ('TV','H2')}
    for person in recipients:
        tr=who!=person;te=~tr
        if te.sum()<2:continue
        sel,_=train_selector(p[tr],who[tr],t[tr]);a=_anchor_atlas(p[tr],who[tr],t[tr],False)
        for k in hist:
            th,ka,t0=GRID[sel[k]['index']];hist[k][f'theta0={th:g};kappa={ka:g};t0={t0:g};gamma={sel[k]["gamma"]:g}']+=1
        parts.append(_loss_rows(p[te],who[te],t[te],a,sel))
    df=pd.concat(parts,ignore_index=True);masks={'all_ordered':np.ones(len(df),bool),'adjacent':df.adjacent,'short':df.short,'long':~df.short}
    for label,(x,y) in named.items():masks[label]=(df['from']==x)&(df['to']==y)
    out={k:_benchmark(df.loc[v]) for k,v in masks.items()}
    # Separate honest split, NEVER calibrate using in-sample scores or LOPO predictions from different fits.
    eligible=np.array([g for g in recipients if (who==g).sum()>=2]);order=np.random.default_rng(SEED+37).permutation(eligible);n=max(9,len(order)//4)
    if len(order)-2*n<3:raise ValueError('too few proper-training recipients')
    cal,test=order[:n],order[n:2*n];proper=~np.isin(who,np.r_[cal,test]);sel,_=train_selector(p[proper],who[proper],t[proper]);atlas=_anchor_atlas(p[proper],who[proper],t[proper],False)
    def split_rows(group):
        mask=np.isin(who,group);return _loss_rows(p[mask],who[mask],t[mask],atlas,sel)
    ca,te=split_rows(cal),split_rows(test);regions={}
    for metric,method in [('TV','Power_TV'),('Hellinger','Power_H2')]:
        col=method+'_'+metric;rad=min(1.,conformal_radius(ca.groupby('who')[col].max(),.1));stats={}
        for key,mask in [('all',np.ones(len(te),bool)),('short',te.short),('long',~te.short)]:
            b=te.loc[mask];mx=b.groupby('who')[col].max();stats[key]={**coverage_stats(mx<=rad),'pairs':len(b),'patient_macro_pair_coverage':float((b[col]<=rad).groupby(b.who).mean().mean()) if len(b) else None,'mean_radius':rad if len(b) else None}
        regions[metric]={'model':method,'radius':rad,'calibration_people':len(cal),'test':stats}
    return {'benchmarks':out,'outer_selection_counts':{k:dict(v) for k,v in hist.items()},'split_conformal':regions,'proper_training_people':len(np.unique(who[proper]))}


def run():
    from public_sources import microbiome_members,xlsx_tables,join_microbiome
    from pathlib import Path
    import json
    base=Path(__file__).resolve().parents[1]/'06_Experiments/Unified/results';cohorts={}
    for name,decode in [('phase_offset',nominal),('week_index',week_index)]:
        p,g,t,_,a=read_workbook(name);named={x+'->'+y:(decode(x),decode(y)) for x,y in [('5D_1W','6D_1W'),('6D_1W','2W_3M'),('2W_3M','5W_3M')]};cohorts[name]={'source_sha256':a['sha256'],**point_and_regions(p,g,t,named)}
    raw,source=microbiome_members();_,head,body=xlsx_tables(raw['01_metadata/Sample_metadata.xlsx'])[0];md=pd.DataFrame(body,columns=head)
    for site in ('Gut','Oral'):
        rel='02_taxonomic_profiles/'+site.lower()+'_species_relative_abundance.tsv';p,g,t,_,a=join_microbiome(md,raw[rel],site);cohorts[site]={'source_sha256':source['members'][rel]['sha256'],**point_and_regions(p,g,t,{})}
    for filename,names,key in [('molecular_v2',['phase_offset','week_index'],'clocks'),('zenodo_microbiome',['Gut','Oral'],'sites')]:
        ref=json.loads((base/(filename+'.json')).read_bytes())['results'][key]
        for n in names:
            for block in ['adjacent','all_ordered']:
                for d in ['TV','Hellinger']:
                    a=cohorts[n]['benchmarks'][block]['methods']['v2'][d]['loss']['mean'];b=ref[n]['benchmarks'][block]['metrics']['FR_OU_dual_regime'][d]['mean'];np.testing.assert_allclose(a,b,atol=3e-9,rtol=0)
    return {'cohorts':cohorts,'theta0':THETA,'kappa':KAPPA,'t0':T0,'gamma':GAMMA,'seed':SEED,'selection':'Exhaustive clock grid on exact spherical arc; then exhaustive power family at the selected clock. Separate TV and squared-Hellinger objectives over all inner LOPO recipient means. Parameter frequencies are aggregate, not weights. Frozen v2 recipient-macro comparators independently matched.','coverage':'Random group split; proper-training nested selection. One maximum per calibration person bounds all their scheduled pairs simultaneously, marginal over exchangeable recipients. Metric-specific regions; not joint across metrics or conditional on lag. 95% exact test-person binomial intervals assume iid recipients.','uncertainty':'10000 paired participant bootstrap draws, conditional on OOF fits; marginal exploratory intervals, no multiple-comparison or independent-cohort significance claim.'}
