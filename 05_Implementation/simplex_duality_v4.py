"""Common-subgradient TV medians and compact nested, patient-disjoint selection on simplices."""
import gc
from collections import Counter
import numpy as np
import pandas as pd
from scipy.special import xlogy
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from cohort_audit import group_splits
from riemannian_ou import edges,read_workbook,nominal,week_index
from v3_math import fraction,conformal_radius,coverage_stats,mean_ci,SEED
from semigroup_v3 import train_selector,_anchor_atlas,_loss_rows

CLOCKS=((0,2,.5),(0,1.5,5),(.10,0,1),(.05,.4,2))
FAMILY=('normalized_median','exact_median','exact_power','Huber','spherical_power');GRID=[('LOCF',0)]+[(m,k) for m in FAMILY for k in range(4)]


def _water(n,get):
    # Order statistics have identical subgradient intervals in every coordinate.
    a,b=0,n-1
    while b-a>1:
        k=(a+b)//2
        if get(k).sum()<1:a=k
        else:b=k
    l,h=get(a),get(b);span=(h-l).sum();w=np.clip((1-l.sum())/span,0,1) if span>0 else 0.;q=l+w*(h-l)
    if abs(q.sum()-1)>2e-10:raise ArithmeticError('missing unit-mass bracket')
    return q


def tv_median(p):
    p=np.asarray(p,float)
    if p.ndim!=2 or not len(p) or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-10,rtol=0):raise ValueError('expected probability rows')
    s=np.sort(p,axis=0);return _water(len(s),lambda k:s[k])


def median_without(sorted_rows,row):
    s=sorted_rows
    if len(s)<2:raise ValueError('empty leave-one-out sample')
    return _water(len(s)-1,lambda k:np.where(row<=s[k],s[k+1],s[k]))


def huber_path(p,q,f,delta):
    p,q,f=np.asarray(p),np.asarray(q),np.asarray(f);d=np.abs(q-p)
    if delta<=0 or (f<0).any() or (f>1).any():raise ValueError('invalid Huber path')
    t=np.where(f==.5,.5*d,np.where(f<.5,np.minimum(f*d,delta*f/np.maximum(1-f,1e-15)),d-np.minimum((1-f)*d,delta*(1-f)/np.maximum(f,1e-15))))
    z=p+np.sign(q-p)*t;return z/z.sum(axis=-1,keepdims=True)


def scale_inputs(p,a,dt):return np.column_stack([.5*np.abs(p-a).sum(1),-xlogy(p,p).sum(1),np.log1p(dt)])


def atlas(p,g,t,inner):
    out={};fallback=0
    for day in np.unique(t):
        ii=np.flatnonzero(t==day);v=p[ii];s=np.sort(v,axis=0);root=np.sqrt(v).sum(0);n=len(v)
        if len(np.unique(g[ii]))!=n:raise ValueError('duplicate patient/day')
        for j in (range(n) if inner and n>1 else [] if inner else [-1]):
            exc=j>=0;N=n-int(exc);get=(lambda k:np.where(v[j]<=s[k],s[k+1],s[k])) if exc else (lambda k:s[k]);med=(get((N-1)//2)+get(N//2))*.5;exact=_water(N,get);rr=(root-np.sqrt(v[j]) if exc else root)**2;rr/=rr.sum();fallback+=int(med.sum()==0);out[ii[j] if exc else day]=(med/med.sum() if med.sum()>0 else rr,exact,rr)
    return out,fallback


def batches(p,g,t,at,inner,choices):
    ee,adj=edges(g,t)
    for start in range(0,len(ee),24):
        idx=slice(start,start+24);i,j=ee[idx].T;x,y=p[i],p[j];anchors=list(zip(*(at.get(v if inner else t[v],(p[u],)*3) for u,v in zip(i,j))));med,ex,sph=map(np.asarray,anchors);dt=t[j]-t[i];fr=[fraction(t[i],t[j],*c)[:,None] for c in CLOCKS];pred={}
        for key in choices:
            m,k=GRID[key];f=fr[k];a=med if m=='normalized_median' else sph if m=='spherical_power' else ex
            if m=='LOCF':z=x
            elif m in ('normalized_median','exact_median'):z=x*(1-f)+a*f
            elif m=='Huber':z=huber_path(x,a,f,1/x.shape[1])
            else:
                power=.25 if m=='spherical_power' else .65;z=((1-f)*x**power+f*a**power)**(1/power);z/=z.sum(1,keepdims=True)
            pred[key]=(.5*np.abs(z-y).sum(1),np.linalg.norm(np.sqrt(z)-np.sqrt(y),axis=1)/np.sqrt(2),a)
        yield i,j,adj[idx],pred


def select(p,g,t):
    at,_=atlas(p,g,t,True);ee,_=edges(g,t);uids,size=np.unique(g[ee[:,0]],return_counts=True);loss=np.zeros(len(GRID));choices=range(len(GRID))
    for i,j,adj,pred in batches(p,g,t,at,True,choices):
        wt=1/size[np.searchsorted(uids,g[i])];loss+=np.array([wt@pred[k][0] for k in choices])
    best={'selected':int(np.argmin(loss))};best.update({m:idx+int(np.argmin(loss[idx:idx+4])) for m,idx in zip(FAMILY,range(1,len(GRID),4))});return best


def score_rows(p,g,t,at,chosen):
    rows=[];keys=list(dict.fromkeys(chosen.values()))
    for i,j,adj,results in batches(p,g,t,at,False,keys):
        frame=pd.DataFrame({'who':g[i],'from':t[i],'to':t[j],'adjacent':adj,'short':(t[j]-t[i])<=3});dx=scale_inputs(p[i],results[chosen['selected']][2],t[j]-t[i]);frame[['distance','entropy','lag']]=dx
        for m,k in chosen.items():frame[m+'_TV'],frame[m+'_Hellinger']=results[k][:2]
        rows.append(frame)
    return pd.concat(rows,ignore_index=True)


def cross(proper,eval_,p,g,t):
    chosen=select(p[proper],g[proper],t[proper]);at,_=atlas(p[proper],g[proper],t[proper],False);return score_rows(p[eval_],g[eval_],t[eval_],at,{'selected':chosen['selected']})


def regions(p,g,t):
    unique,counts=np.unique(g,return_counts=True);order=np.random.default_rng(SEED+37).permutation(unique[counts>=2]);n=max(9,len(order)//4);cal,test=order[:n],order[n:2*n];mask=~np.isin(g,np.r_[cal,test]);idx=np.flatnonzero(mask);ca=cross(mask,np.isin(g,cal),p,g,t);te=cross(mask,np.isin(g,test),p,g,t);dev=pd.concat([cross(idx[a],idx[b],p,g,t) for a,b in group_splits(g[mask],3,SEED+11)],ignore_index=True);cols=['distance','entropy','lag'];out={}
    for metric in ('TV','Hellinger'):
        col='selected_'+metric;target=np.log(np.maximum(.001,dev[col]));loss=np.zeros(2)
        for a,b in group_splits(dev.who,3,SEED+12):
            for k,reg in enumerate((1,10)):
                m=make_pipeline(StandardScaler(),Ridge(reg)).fit(dev.iloc[a][cols],target.iloc[a]);loss[k]+=pd.Series((target.iloc[b].to_numpy()-m.predict(dev.iloc[b][cols]))**2).groupby(dev.who.iloc[b].to_numpy()).mean().sum()
        reg=(1,10)[np.argmin(loss)];m=make_pipeline(StandardScaler(),Ridge(reg)).fit(dev[cols],target);sc,st=[np.maximum(.001,np.exp(m.predict(z[cols]))) for z in (ca,te)];stats={};radii={};hits={}
        for name,cw,tw in [('constant',np.ones(len(ca)),np.ones(len(te))),('local',sc,st)]:
            q=conformal_radius((ca[col]/cw).groupby(ca.who).max(),.1);r=np.minimum(1.,tw*q);hit=te[col]<=r;rad=pd.Series(r,index=te.index);per={}
            for b,ii in [('all',np.ones(len(te),bool)),('short',te.short),('long',~te.short)]:
                gr=te.loc[ii,'who'];per[b]={'pairs':len(gr),'simultaneous':coverage_stats(hit[ii].groupby(gr).all()),'macro_radius':mean_ci(rad[ii].groupby(gr).mean()) if len(gr) else None,'macro_coverage':mean_ci(hit[ii].groupby(gr).mean()) if len(gr) else None}
            radii[name]=rad.groupby(te.who).mean();hits[name]=hit.groupby(te.who).mean();stats[name]=per
        out[metric]={'ridge':reg,'cal_people':n,'test_people':n,'methods':stats,'local_minus_constant_radius':mean_ci(radii['local']-radii['constant']),'local_minus_constant_coverage':mean_ci(hits['local']-hits['constant'])}
    del dev,ca,te;gc.collect();return out


def cohort_run(p,g,t,early):
    parts=[];hist=Counter();fallback=0
    for who in np.unique(g):
        te=g==who;tr=~te
        if te.sum()<2:continue
        sel=select(p[tr],g[tr],t[tr]);at,n=atlas(p[tr],g[tr],t[tr],False);fallback+=n;hist[str(GRID[sel['selected']])]+=1;row=score_rows(p[te],g[te],t[te],at,sel);frozen,_=train_selector(p[tr],g[tr],t[tr]);old=_loss_rows(p[te],g[te],t[te],_anchor_atlas(p[tr],g[tr],t[tr],False),frozen);assert np.array_equal(row[['who','from','to']],old[['who','from','to']]);
        for k in ('LOCF','v2','Power_TV'):
            for metric in ('TV','Hellinger'):row[k+'_'+metric]=old[k+'_'+metric].to_numpy()
        parts.append(row);del at,old
    d=pd.concat(parts,ignore_index=True);out={};blocks={'all_ordered':np.ones(len(d),bool),'adjacent':d.adjacent}
    if early is not None:blocks['D5_to_D6']=(d['from']==early[0])&(d['to']==early[1])
    for name,mask in blocks.items():
        b=d.loc[mask];mm=b.groupby('who').mean(numeric_only=True);vals={}
        for k in ['selected',*FAMILY,'LOCF','v2','Power_TV']:
            vals[k]={}
            for metric in ['TV','Hellinger']:
                v=mm[k+'_'+metric];vals[k][metric]={'loss':mean_ci(v),**{'minus_'+j:mean_ci(v-mm[j+'_'+metric]) for j in ('LOCF','v2','Power_TV') if k!=j}}
        out[name]={'people':len(mm),'pairs':len(b),'methods':vals}
    del d,parts;gc.collect();return {'blocks':out,'selected_clock_path_counts':dict(hist),'outer_zero_median_mass_anchor_count':fallback,'zero_fraction':float(np.mean(p==0)),'features':p.shape[1],'regions':regions(p,g,t)}


def run():
    from public_sources import microbiome_members,xlsx_tables,join_microbiome
    out={}
    for name,decode in [('phase_offset',nominal),('week_index',week_index)]:
        p,g,t,_,a=read_workbook(name);out[name]=dict(source_sha256=a['sha256'],**cohort_run(p,g,t,(decode('5D_1W'),decode('6D_1W'))));del p,g,t;gc.collect()
    raw,source=microbiome_members();_,h,body=xlsx_tables(raw['01_metadata/Sample_metadata.xlsx'])[0];md=pd.DataFrame(body,columns=h);del body
    for site in ('Gut','Oral'):
        rel='02_taxonomic_profiles/'+site.lower()+'_species_relative_abundance.tsv';p,g,t,_,a=join_microbiome(md,raw.pop(rel),site);out[site]=dict(source_sha256=source['members'][rel]['sha256'],**cohort_run(p,g,t,None));del p,g,t;gc.collect()
    return {'cohorts':out,'seed':SEED,'library_size':len(GRID),'uncertainty':'Fixed-prediction paired patient bootstrap; simultaneous calibration at patient maximum, not conditional validity at each lag. Days 5/6 apply only to the urine schedules. Power-TV denotes the fully refit v3 comparator.'}
