"""Deterministic Fisher–Rao geodesic relaxation, not a fitted stochastic diffusion.
Root sphere uses unit radius; conventional multinomial FR distance = 2 * angle.
Nominal time is a sensitivity convention, not recovered specimen calendar dates.
"""
from collections import defaultdict,Counter
import importlib.util
import io,re,zipfile,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from defusedxml import ElementTree as ET

GRID=np.array([0.,*list(np.log(2)/np.array([365.,90.,30.,7.,1.]))])
EPS=1e-10; HALF_MEMORY=7.; B=10_000; SEED=27181
NS='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'

def simplex(p):
    p=np.asarray(p,float)
    if p.ndim!=1 or (p<0).any() or not np.isfinite(p).all() or not np.isclose(p.sum(),1,rtol=0,atol=1e-9):raise ValueError('not a composition')
    return p

def log_map(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if x.shape!=y.shape or not np.isclose(x@x,1) or not np.isclose(y@y,1):raise ValueError('expected unit roots')
    d=np.clip(x@y,-1,1);a=np.arccos(d);v=y-d*x
    if np.linalg.norm(v)<1e-14:
        if d<0:raise ValueError('antipodal ambiguity')
        return v*0
    return a*v/np.linalg.norm(v)

def exp_map(x,v):
    x,v=np.asarray(x,float),np.asarray(v,float)
    if not np.isclose(x@x,1) or abs(x@v)>1e-8:raise ValueError('not a tangent vector')
    a=np.linalg.norm(v);return x.copy() if a<1e-15 else np.cos(a)*x+np.sin(a)*v/a

def geodesic(p,q,t):
    p,q=simplex(p),simplex(q)
    if not 0<=t<=1:raise ValueError('outside positive-sphere interpolation')
    if t==0:return p.copy()
    if t==1:return q.copy()
    x=np.sqrt(p);r=exp_map(x,t*log_map(x,np.sqrt(q)));assert r.min()>=-1e-12;r=np.maximum(r,0)**2;return r/r.sum()

def relax(p,q,dt,theta):
    if dt<0 or theta<0:raise ValueError('noncausal duration/rate')
    return geodesic(p,q,-np.expm1(-theta*dt))

def clr_memory(history,times,origin,half_life,pseudocount):
    x=np.asarray(history,float);t=np.asarray(times,float)
    if len(t)!=len(x) or not len(x) or np.any(t>origin) or np.any(np.diff(t)<0) or half_life<=0 or pseudocount<=0:raise ValueError('invalid memory/history')
    if (x<0).any() or not np.isfinite(x).all() or not np.allclose(x.sum(1),1):raise ValueError('invalid memory compositions')
    # Explicit component floor on relative fractions, not an inferred detection threshold.
    l=np.log(np.maximum(x,pseudocount));l-=l.mean(axis=1,keepdims=True);w=np.exp2((t-t.max())/half_life);u=np.average(l,axis=0,weights=w);v=np.exp(u-u.max());return v/v.sum()

def nominal(tag):
    n,a,k,b=re.fullmatch(r'(\d+)([DW])_(\d+)([WM])',tag).groups();n,k=int(n),int(k)
    if a=='D' and b=='W':return 7*(k-1)+n
    if b=='M':return (k-1)*30.4375+(n if a=='D' else 7*(n-1)+4)
    raise ValueError('unrecognized nominal slot')

def week_index(tag):
    n,a,k,b=re.fullmatch(r'(\d+)([DW])_(\d+)([WM])',tag).groups();n,k=int(n),int(k)
    if a=='D':return (k-1)*7+n if b=='W' else None
    return (n-1)*7+4


def read_workbook(clock_mode='phase_offset'):
    file=Path(__file__).resolve().parents[1]/'06_Experiments/Temporal_Feasibility/molecular_profile_probe.py';sp=importlib.util.spec_from_file_location('locked_public_ingestion',file);src=importlib.util.module_from_spec(sp);sp.loader.exec_module(src);buf=src.retrieve(None)
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        assert sum(m.file_size for m in z.infolist())<240_000_000
        ss=[''.join(t.text or '' for t in s.iter(NS+'t')) for s in ET.fromstring(z.read('xl/sharedStrings.xml'))];views=[]
        for sheet in [1,2]:
            with z.open('xl/worksheets/sheet%d.xml'%sheet) as f:
                it=(r for _,r in ET.iterparse(f,events=('end',)) if r.tag==NS+'row');header=next(it);labels=[ss[int(c.findtext(NS+'v'))] for c in header.findall(NS+'c')[1:]];assert len(labels)==501
                if sheet==1:names=labels
                else:assert names==labels
                matrix=[]
                for row in it:
                    cc=row.findall(NS+'c');assert len(cc)==502;matrix.append([float(c.findtext(NS+'v','nan')) if c.get('t','n')=='n' else float('nan') for c in cc[1:]]);row.clear()
                views.append(np.array(matrix,float).T)
    X,V=views;assert X.shape==(501,2901) and V.shape==(501,1) and np.isfinite(X).all() and (X>=0).all() and (X.sum(1)>0).all();X/=X.sum(1,keepdims=True);keys=[];slots=[]
    for lab in names:
        m=re.fullmatch(r'Patient_(\d+)_(\d+[DW]_\d+[WM])',lab,re.I);assert m is not None;keys.append(m[1]);slots.append(m[2].upper())
    if clock_mode not in ('phase_offset','week_index'):raise ValueError('unknown clock')
    to_day=nominal if clock_mode=='phase_offset' else week_index
    aliases={}
    for tag in sorted(set(slots)):
        day=to_day(tag)
        if day is not None:aliases.setdefault(day,tag)
    collapsed=defaultdict(list);excluded=0
    for i,(person,tag) in enumerate(zip(keys,slots)):
        day=to_day(tag)
        if day is None:excluded+=1;continue
        collapsed[person,aliases[day]].append(i)
    labels=sorted(collapsed,key=lambda z:(z[0],to_day(z[1]),z[1]));A=np.stack([X[collapsed[k]].mean(0) for k in labels]);persons=np.array([k[0] for k in labels]);tags=np.array([k[1] for k in labels]);t=np.array([to_day(k) for k in tags]);
    if len(set(to_day(tag) for tag in set(tags)))!=len(set(tags)):raise ValueError('colliding time labels; need explicit mapping')
    week=np.array([v.endswith('_1W') for v in slots]);audit={'source_doi':src.DOI,'sha256':src.SHA,'n_sample_columns':len(X),'distinct_people':len(set(keys)),'n_features':X.shape[1],'replicate_columns_collapsed':len(X)-len(A),'zero_fraction':float((X==0).mean()),'slot_support':{tag:int((tags==tag).sum()) for tag in sorted(set(tags),key=nominal)},'nominal_day_by_slot':{tag:nominal(tag) for tag in set(tags)},'volume_sheet_rows':1,'volume_week1_finite':int(np.isfinite(V.ravel()[week]).sum()),'volume_week1_positive':int((V.ravel()[week]>0).sum()),'source_label_fields':'Both sheets have the same anonymous participant/time headers; Sheet2 contains one volume row. Independent person-to-12mo-creatinine-group key NOT present. No clinical grouping inferred from ID, order, paper group counts, volume or outcome. No supervised group-label fit.'}
    if clock_mode=='week_index':audit.update(clock_mode=clock_mode,ambiguous_day_in_month_columns_excluded=excluded,replicate_columns_collapsed=len(X)-excluded-len(A),nominal_day_by_slot={tag:to_day(tag) for tag in set(tags)},same_week_cross_phase_slots_pooled=True)
    return A,persons,t,tags,audit

def edges(person,times):
    pairs=[];adj=[]
    for k in np.unique(person):
        ids=np.where(person==k)[0];ids=ids[np.argsort(times[ids])]
        if np.any(np.diff(times[ids])<=0):raise ValueError('ambiguous chronology')
        for i,j in itertools.combinations(range(len(ids)),2):pairs.append((ids[i],ids[j]));adj.append(j==i+1)
    return np.asarray(pairs,int),np.array(adj,bool)

def inner_theta(R,people,t,ed,outer,grid=GRID,source_roots=None):
    """Each inner query removes BOTH outer person and inner validation person from its destination anchor.
    Vectorized leave-one-out norm/dot identities; held-out person's root never enters a training sum.
    Chooses patient-macro squared Hellinger. Theta=0 is the exact tie-preferred null model.
    """
    src=R if source_roots is None else source_roots
    e=ed[people[ed[:,0]]!=outer];ii,jj=e.T;assert np.all(people[ii]==people[jj]);counts=Counter(people[ii]);w=np.array([1/counts[v] for v in people[ii]]);obj=np.zeros(len(grid))
    for dest in np.unique(t[jj]):
        k=np.where(t[jj]==dest)[0];a,b=ii[k],jj[k];ids=np.where((people!=outer)&(t==dest))[0];xy=np.einsum('ij,ij->i',src[a],R[b]);S=R[ids].sum(0)
        if len(ids)<=1:obj+=np.sum(w[k]*(1-xy));continue
        # One averaged observation per person per slot; b is the inner person's only member of ids.
        by=R[b]@S;length=np.sqrt(np.maximum(1e-30,S@S-2*by+1));xc=np.clip((src[a]@S-xy)/length,-1,1);yc=np.clip((by-1)/length,-1,1);angle=np.arccos(xc)[:,None];frac=-np.expm1(-(t[b]-t[a])[:,None]*np.asarray(grid));den=np.sin(angle);good=den>1e-10;safe=np.where(good,den,1);l=np.where(good,np.sin((1-frac)*angle)/safe,1-frac);r=np.where(good,np.sin(frac*angle)/safe,frac);d=1-np.clip(l*xy[:,None]+r*yc[:,None],-1,1);obj+=(w[k,None]*d).sum(0)
    return float(grid[np.argmin(obj)]),obj/w.sum()

def distances(p,q):return (.5*np.abs(p-q).sum(),np.linalg.norm(np.sqrt(p)-np.sqrt(q))/np.sqrt(2))

def score_block(data,methods):
    # Reduce visits to one paired vector per person, then use shared bootstrap draws for both methods/metrics.
    g=data.groupby('person',sort=True)[[m+'_'+d for m in methods for d in ['TV','Hellinger']]].mean();n=len(g);res={'persons':n,'pairs':len(data),'metrics':{}}
    if n<2:return {**res,'status':'support <2: no individual scores or bootstrap interval released'}
    draw=np.random.default_rng(SEED).integers(n,size=(B,n));
    for m in methods:
        z={}
        for d in ['TV','Hellinger']:
            err=g[m+'_'+d].to_numpy();delta=err-g['LOCF_'+d].to_numpy();z[d]={'mean':float(err.mean()),'mean_ci95':np.quantile(err[draw].mean(1),[.025,.975]).tolist(),'delta_vs_LOCF':float(delta.mean()),'paired_delta_ci95':np.quantile(delta[draw].mean(1),[.025,.975]).tolist()}
        res['metrics'][m]=z
    return res

def benchmark(clock_mode='phase_offset'):
    P,people,t,tags,audit=read_workbook(clock_mode);R=np.sqrt(P);ed,adj=edges(people,t);methods=['LOCF','population','CLR_EW7','FR_OU'];rec=[];smooth=[];theta_counts=Counter();firstweek=[];no_anchor=0
    extra=clock_mode=='week_index';selected_memory=Counter()
    if extra:
        methods+=['arithmetic_matched_anchor_rate','joint_memory_FR_OU'];memory=np.empty_like(P)
        for person in np.unique(people):
            own=np.flatnonzero(people==person)
            for i in own:
                before=own[t[own]<=t[i]];memory[i]=clr_memory(P[before],t[before],t[i],HALF_MEMORY,EPS)
        memroot=np.sqrt(memory)
    for person in np.unique(people):
        own=np.where(people==person)[0];own=own[np.argsort(t[own])];theta,raw_loss=inner_theta(R,people,t,ed,person);theta_counts[theta]+=1
        if extra:
            mt,ml=inner_theta(R,people,t,ed,person,source_roots=memroot);use_memory=ml.min()<raw_loss.min()-1e-13;chosen=mt if use_memory else theta;selected_memory['CLR7' if use_memory else 'last']+=1
        anchors={}
        for dest in np.unique(t):
            ids=(people!=person)&(t==dest)
            if ids.any():u=R[ids].sum(0);anchors[dest]=(u/np.linalg.norm(u))**2
        mem={i:clr_memory(P[own[t[own]<=t[i]]],t[own[t[own]<=t[i]]],t[i],HALF_MEMORY,EPS) for i in own}
        for pair_idx in np.where(people[ed[:,0]]==person)[0]:
            i,j=ed[pair_idx];assert t[i]<t[j];a=anchors.get(t[j],P[i]);no_anchor+=t[j] not in anchors;pred=dict(zip(methods,[P[i],a,mem[i],relax(P[i],a,t[j]-t[i],theta)]));row={'person':person,'edge':tags[i]+'->'+tags[j],'adj':bool(adj[pair_idx])}
            if extra:
                frac=-np.expm1(-theta*(t[j]-t[i]));pred['arithmetic_matched_anchor_rate']=(1-frac)*P[i]+frac*a;pred['joint_memory_FR_OU']=relax(mem[i] if use_memory else P[i],a,t[j]-t[i],chosen)
            for name,val in pred.items():row[name+'_TV'],row[name+'_Hellinger']=distances(val,P[j])
            rec.append(row)
            if adj[pair_idx] and t[j]<=7:firstweek.append((person,2*np.arccos(np.clip(R[i]@R[j],0,1))/(t[j]-t[i]),row['FR_OU_Hellinger']))
        idx={tags[i]:i for i in own}
        if all(v+'D_1W' in idx for v in ['4','5','6']):
            a,b,c=[P[idx[str(k)+'D_1W']] for k in (4,5,6)];row={'person':person}
            for name,val in [('LOCF',a),('euclidean_midpoint',(a+c)/2),('FR_midpoint',geodesic(a,c,.5))]:row[name+'_TV'],row[name+'_Hellinger']=distances(val,b)
            smooth.append(row)
    df=pd.DataFrame(rec);out={'all_ordered':score_block(df,methods),'adjacent':score_block(df[df.adj],methods),'day5_retrospective':score_block(pd.DataFrame(smooth),['LOCF','euclidean_midpoint','FR_midpoint'])};cells={str(k):score_block(z,methods) for k,z in df.groupby('edge',sort=True)}
    for name in ['5D_1W->6D_1W','6D_1W->2W_3M','2W_3M->5W_3M']:out[name]=cells.get(name,{'persons':0,'pairs':0,'status':'no observed pair'})
    early=pd.DataFrame(firstweek,columns=['person','velocity','residual']).groupby('person')[['velocity','residual']].mean();audit.update(week1_velocity_residual_people=len(early),week1_mean_person_FR_velocity=float(early.velocity.mean()),week1_mean_person_OOF_residual=float(early.residual.mean()),pairs_without_training_destination_anchor=int(no_anchor),ordered_pairs=len(ed),adjacent_pairs=int(adj.sum()))
    if extra:audit.update(selected_memory_outer_folds=dict(selected_memory),ablation='Additional exploratory nominal week clock; same-anchor/rate arithmetic interpolation isolates geodesic choice. Joint history/no-history + theta selection uses inner LOPO only. No endpoint labels used.')
    return {'audit':audit,'theta_grid_per_nominal_day':GRID.tolist(),'outer_theta_counts':dict(theta_counts),'tuning':'Nested LOPO/all ordered transitions; inner patient-macro squared Hellinger. Chordal root-mean target estimated strictly outside BOTH excluded people. Fixed CLR memory half-life 7 nominal days; zero fraction floor 1e-10. OU denotes deterministic geodesic conditional-mean relaxation, not estimation of a diffusion noise law.','timing':('dD_wW = (w-1)*7+d; kW_mM = (m-1)*30.4375+7*(k-1)+4; dD_mM = (m-1)*30.4375+d. Nominal only, not calendar times. Named pairs use no intermediate future history.' if not extra else 'Alternative: week index since transplant (7*(k-1)+4); month phase is not added. One ambiguous 1D_3M column excluded and matching weeks collapsed. Exact calendar times unknown.'),'bootstrap':'10000 resamples of paired out-of-fold recipient means; fixed predictions, conditional on folds and fitted developmental cohort, not full nested refitting or independent replication.','benchmarks':out,'all_slot_to_slot':cells}


def benchmark_v2():
    from compositional_v2 import forecast, specification, MEMORY
    out = {'design':specification(), 'clocks':{}, 'memory_half_life_days_and_fraction_floor':MEMORY,
           'scope':'Exploratory reanalysis of Yozgat urine compositions, not an outcome or stochastic diffusion fit. Joint selector chooses origin and pooled rate within training only.'}
    pairs = [('5D_1W','6D_1W'), ('6D_1W','2W_3M'), ('2W_3M','5W_3M'), ('10W_3M','12W_3M')]
    for clock, decode in [('phase_offset',nominal), ('week_index',week_index)]:
        p, who, t, _, audit = read_workbook(clock)
        # Use nominal-day equivalence, not whichever alias sorts first in a collapsed week.
        blocks = {a+'->'+b: (lambda i,j,x=decode(a),y=decode(b): (t[i]==x)&(t[j]==y)) for a,b in pairs}
        out['clocks'][clock] = {'audit':audit, **forecast(p,who,t,include_memory=True,blocks=blocks)}
    return out
