"""Render both drafts from the same prose and exact aggregate JSON number tokens.
Run python -I -B .../manuscript.py save|check. publish-v3 advances only the digest-verified v2 draft pair after archiving it.
"""
import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DOC=ROOT/'08_Documentation'


class Number(str):
    """A numeric token read from JSON, before any float conversion."""


def decode(text):
    def bad(value): raise ValueError('nonfinite JSON: '+value)
    return json.loads(text,parse_int=Number,parse_float=Number,parse_constant=bad)


def number(v):
    if not isinstance(v,Number): raise ValueError('expected an executed JSON numeric token')
    return str(v)


def interval(ci): return '['+', '.join(number(v) for v in ci)+']'


def estimate(v,ci): return number(v)+' '+interval(ci)


@lru_cache(None)
def artifact(name):
    if not re.fullmatch('[a-z0-9_]+',name): raise ValueError('invalid source ID')
    doc=decode((HERE/'results'/(name+'.json')).read_bytes())
    if doc['experiment']!=name: raise ValueError('artifact ID mismatch')
    return doc['results']


def token(ref):
    name,path=ref.split(':',1);v=artifact(name)
    for k in path.split('/'): v=v[int(k)] if isinstance(v,list) else v[k]
    return number(v)


def tables():
    tables={}
    def add(key,caption,cols,rows,sources): tables[key]=(caption,cols,rows,sources)
    clocks=artifact('molecular_v2')['clocks'];phase=clocks['phase_offset']['benchmarks']
    model='FR_OU_dual_regime'; rows=[]
    schedule={'5D_1W->6D_1W':'D5 to D6','6D_1W->2W_3M':'D6 to W2','2W_3M->5W_3M':'W2 to W5','adjacent':'Adjacent','all_ordered':'All ordered'}
    def delta(block,metric):
        if not block['metrics']: return 'Not estimable'
        v=block['metrics'][model][metric];return estimate(v['delta_vs_LOCF'],v['paired_delta_ci95'])
    for clock,q in clocks.items():
        for edge,label in schedule.items():
            b=q['benchmarks'][edge];rows.append([clock,label,b['persons']+' / '+b['pairs'],delta(b,'TV'),delta(b,'Hellinger')])
    add('urine','Urine: dual-regime minus persistence error (paired 95% intervals). W2 and W5 denote the source slot labels; equal nominal weeks are pooled on the week-index clock.', ['Clock','Transition','People / pairs','TV difference','Hellinger difference'],rows,['molecular_v2'])
    rows=[]
    for m in ['LOCF','Pop_Euclidean','Pop_Spherical','Arith_Euclidean','Arith_SphAnchor','FR_OU_pooled',model,'CLR_EW7','CLR_EW1_5','joint_memory_FR_OU']:
        rows.append([m]+[phase[b]['metrics'][m][d]['mean'] for b in ['5D_1W->6D_1W','all_ordered'] for d in ['TV','Hellinger']])
    add('methods','Urine: recipient-mean error on the phase-offset clock. Both arithmetic paths use the same rate as the dual-regime forecast.', ['Method','D5 to D6 TV','D5 to D6 Hellinger','All TV','All Hellinger'],rows,['molecular_v2'])
    sites=artifact('zenodo_microbiome')['sites'];rows=[]
    for site,q in sites.items():
        for key,label in [('Pre->Post_1M-','Pre to early'),('Post_1M-->Post_1-3M','Early to intermediate'),('Post_1-3M->Post_6M+','Intermediate to late'),('adjacent','Adjacent'),('all_ordered','All ordered')]:
            b=q['benchmarks'][key];rows.append([site,label,b['persons']+' / '+b['pairs'],delta(b,'TV'),delta(b,'Hellinger')])
    add('sites','Gut and oral replication: dual-regime minus persistence on the numeric nominal-day clock. Early, intermediate and late are the deposited post-transplant stages. No numeric-day Pre forecasts were possible.', ['Site','Transition','People / pairs','TV difference','Hellinger difference'],rows,['zenodo_microbiome'])
    rows=[]
    for name,b in [('Urine (phase)',phase['all_ordered']),('Urine (week)',clocks['week_index']['benchmarks']['all_ordered'])]+[(k,v['benchmarks']['all_ordered']) for k,v in sites.items()]:
        for contrast,label in [('Pop_Spherical minus Pop_Euclidean','Population only: spherical minus Euclidean'),('Arith_SphAnchor minus Arith_Euclidean','Arithmetic, matched rate: spherical minus Euclidean'),('FR_OU_dual_regime minus Arith_SphAnchor','Fixed spherical anchor: geodesic minus arithmetic')]:
            v=b['paired_contrasts'][contrast];rows.append([name,label]+[estimate(v[d]['mean_delta'],v[d]['ci95']) for d in ['TV','Hellinger']])
    add('geometry','What changes when only the anchor or only the path changes? All-ordered paired differences and 95% intervals. Negative favors the first choice.', ['Specimen / clock','Change','TV difference','Hellinger difference'],rows,['molecular_v2','zenodo_microbiome'])
    a=artifact('polytope')['assays'];rows=[]
    for k,label in [('ideal_C1q_C4d_contrast','Classical-sensitive'),('ideal_MASP2','Lectin-sensitive'),('C1q_10pct_lectin_crossresponse','Classical with cross-response'),('ideal_Bb','Alternative-sensitive'),('duplicate_common_C3','Duplicate shared C3')]:
        v=a[k];rows.append([label]+[v[s] for s in ['Brier_gain_contrast_sensitive_design_risk','expected_width_drop','strict_sign_resolved_prior_mass','Brier_gain_invariant_risk']])
    add('assays','Idealized assay value under the specified prior; no measurements or outcomes from patients enter this table.', ['Response law','Brier gain','Width decrease','Sign-resolved mass','Invariant-risk gain'],rows,['polytope'])
    t=artifact('thoracic');rows=[]
    for key,label in [('365','Fixed 365 d'),('730','Fixed 730 d'),('all','Fixed, pooled'),('gap','Observed query date')]:
        b=t['observed_gap_forecast']['results']['all'] if key=='gap' else t['forecast']['results'][key];v=b['methods']
        rows.append([label,b['people'],v['locf']['person_macro_mae'],v['inner_selected_OU']['person_macro_mae'],v['continuous_time_residual_HGB']['person_macro_mae'],interval(v['continuous_time_residual_HGB']['paired_MAE_delta_CI_1000'])])
    add('labs','Thoracic creatinine: held-out person-mean absolute error in source units. Interval is the paired residual-model minus persistence difference.', ['Target','People','Persistence','Selected OU','Residual HistGB','95% interval'],rows,['thoracic'])
    rows=[]
    for k,label in [('clock','Clock'),('physiology','Physiology'),('clock_physiology','Clock + physiology'),('joint_initial_HLA_as_if_available','With initial HLA')]:
        b=t['cif'][k]['platt'];rows.append([label,b['events'],b['brier_ipcw'],b['citl_offset'],b['slope'],b['auc_ipcw'],b['ap_ipcw']])
    add('cif','Death-first reported thoracic graft failure, one year after the follow-up-based landmark. Development-only Platt calibration; initial HLA is an as-if-available sensitivity.', ['Inputs','Events','IPCW Brier','CITL','Slope','AUROC','AP'],rows,['thoracic'])
    g=artifact('geo_v2')['accessions'];rows=[]
    for acc,b in g.items():
        for k,label in [('abs_signed_sum','Absolute signed sum'),('total_magnitude','Sum of magnitudes')]:
            v=b['group_stability'][k];rows.append([acc,label,v['observed']['tau'],v['permuted']['tau'],v['observed']['jaccard'],v['permuted']['jaccard']])
    add('groups','Group rank stability versus size-matched permutations of feature labels. Jaccard uses top one including cutoff ties.', ['Series','Summary','Observed tau','Control tau','Observed Jaccard','Control Jaccard'],rows,['geo_v2'])
    rows=[]
    for k in ['Unscaled_ElasticNet','Standard_ElasticNet','Robust_ElasticNet','Unscaled_HistGB','Standard_HistGB','Robust_HistGB']:
        b=g['GSE230858']['oof_model_comparison'][k];rows.append([k,estimate(b['oof_auc'],b['ci95']),estimate(b['delta_vs_unscaled_same_model'],b['paired_delta_ci95'])])
    add('scale','GSE230858: same panel and same held-out recipients. Scale effects compare a model only with its unscaled counterpart; intervals are conditional on fitted scores.', ['Pipeline','OOF AUROC [95% interval]','Difference [95% interval]'],rows,['geo_v2'])
    rows=[]
    for h,b in artifact('uae')['horizons'].items():
        e,g=b['models']['ElasticNet'],b['models']['HistGB'];rows.append([h,e['events'],e['brier_ipcw'],g['brier_ipcw'],e['auc_ipcw'],g['auc_ipcw'],b['ENet_vs_HistGB_global']['tau']])
    add('uae','Native CKD, not transplantation. Scores are for the monotone horizon-risk wrapper; tau compares global absolute survival Shapley ranks.', ['Months','Events','ENet Brier','HistGB Brier','ENet AUROC','HistGB AUROC','Rank tau'],rows,['uae'])
    return tables


ROMAN='I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI'.split()


def tex(s):
    tr={'_':r'\_','%':r'\%','&':r'\&','#':r'\#','{':r'\{','}':r'\}','<':r'\textless{}','>':r'\textgreater{}'}
    return ''.join(tr.get(ch,ch) for ch in s)


def bibliography():
    src=(ROOT/'09_References/References.bib').read_text(encoding='utf-8-sig');out={}
    for m in re.finditer(r'@\w+\{([^,]+),([\s\S]*?)(?=\n@|\Z)',src):
        key,s=m.groups()
        if key in out: raise ValueError('duplicate citation key '+key)
        out[key]={n:a.group(1) for n in ['title','year','journal','booktitle','doi','url'] if (a:=re.search(r'\b'+n+r'\s*=\s*\{([^}]+)\}',s,re.I))}
        out[key]['link']='https://doi.org/'+out[key]['doi'] if 'doi' in out[key] else out[key].get('url')
    return out


def publication_tables():
    dyn='unified_semigroup_v3';geo='geo_coalition_v3';sur='uae_monotone_v2';clin='thoracic_conformal_manski'
    co=artifact(dyn)['cohorts'];series=artifact(geo)['series'];uae=artifact(sur)['models'];clinical=artifact(clin);idn=clinical['identification'];tab={}
    def put(key,caption,cols,rows,src):tab[key]=(caption,cols,rows,[src])
    def ci(z):return estimate(z['mean'],z['ci95']) if z['mean'] is not None else 'Not estimable'
    def cp(z):return (z['covered']+'/'+z['people']+' '+interval(z['exact_ci95'])) if z['coverage'] is not None else 'No support'
    rows=[];obj=[];reg=[]
    for n in ('phase_offset','week_index','Gut','Oral'):
        q=co[n]
        for k in (['5D_1W->6D_1W','adjacent','all_ordered'] if n in ('phase_offset','week_index') else ['adjacent','all_ordered']):
            b=q['benchmarks'][k];z=b['methods'];rows.append([n,k.replace('5D_1W->6D_1W','Day 5 to 6'),b['people']+'/'+b['pairs'],z['LOCF']['TV']['loss']['mean'],z['v2']['TV']['loss']['mean'],z['Power_TV']['TV']['loss']['mean'],ci(z['Power_TV']['TV']['minus_v2'])])
        for k in ['FR_H2','FR_TV','Power_H2','Power_TV']:
            z=q['benchmarks']['all_ordered']['methods'][k];obj.append([n,k,z['TV']['loss']['mean'],ci(z['TV']['minus_v2']),z['Hellinger']['loss']['mean'],ci(z['Hellinger']['minus_v2'])])
        for d,z in q['split_conformal'].items():
            b=z['test'];reg.append([n,d,z['calibration_people'],z['radius'],cp(b['all']),cp(b['short']),cp(b['long'])])
    put('forecast','Schedule-conditioned forecasts. Recipient-macro TV; negative paired differences favor the smooth-clock power predictor. Both baselines were recomputed on the same held-out observations.', ['Site / clock','Pairs used','People/pairs','Persistence','v2','Power-TV','Difference vs v2 [95% CI]'],rows,dyn)
    put('objective','All ordered transitions. FR uses exact SLERP; Power uses a training-selected path at the same loss-specific clock. H2 denotes inner squared-Hellinger tuning; reported H is unsquared.', ['Site / clock','Path / tuning','TV','TV minus v2 [95% CI]','H','H minus v2 [95% CI]'],obj,dyn)
    put('regions','Separate split-conformal experiment. A person is covered if every eligible target in that row is covered. Entries are covered/eligible with exact binomial intervals; strata have no separate guarantee.', ['Site / clock','Distance','Calibration n','Radius','All','Short','Long'],reg,dyn)
    rows=[]
    for acc,s in series.items():
        for k in ['signed','magnitude','coalition']:
            z=s['games'][k];rows.append([acc,k,z['observed']['tau'],z['permutation_mean_tau'],z['observed']['jaccard'],z['permutation_mean_jaccard'],z['upper_tail_MC_p']])
    put('games','Same fitted margin and empirical background, different definitions of group importance. The upper-tail permutation rank compares observed tau with size-matched feature-label permutations.', ['Series','Game','Tau','Control tau','Jaccard','Control Jaccard','MC tail'],rows,geo)
    z=series['GSE230858']['rashomon'];rows=[[label,ci(z[k])] for k,label in [('prediction_width','Probability width'),('largest_feature_width','Largest feature attribution width'),('largest_group_width','Largest atomic group attribution width'),('separable_certificate_max_group_width','Largest group outer certificate'),('certificate_minus_attained_max_width','Outer minus attained maximum width')]]
    rat=z['rashomon_ratio_mean_max_group_width_over_mean_prediction_width'];rows.append(['Group/prediction ratio of means',estimate(rat,z['ratio_paired_ci95']) if rat is not None else 'Undefined: zero prediction width'])
    put('ambiguity','Recipient-mean range across near-optimal models selected without the outer recipient. Bounds on Shapley contributions and probability widths are on the probability, not raw-margin, scale.', ['Quantity','Estimate [95% paired-recipient interval]'],rows,geo)
    rows=[];dist=[]
    for name,s in uae.items():
        for h,z in s['horizons'].items():
            rows.append([name,h,z['coupled']['events'],z['raw']['brier_ipcw'],z['cummax']['brier_ipcw'],z['coupled']['brier_ipcw'],z['coupled']['auc_ipcw'],z['coupled']['slope'],z['coupled']['ece_10_fixed_weighted']]);dist.append([name,h,ci(z['coupled_minus_projected_Brier']),ci(z['projection_probability_increase']),ci(z['projection_survival_SHAP_L1'])])
    put('hazard','Native CKD: out-of-fold IPCW performance. Three Brier columns distinguish a raw binary fit, its cumulative-maximum projection and a separately fitted coupled hazard. AUROC, slope and ECE are for the latter.', ['Model','Month','Events','Raw Brier','Proj. Brier','Hazard Brier','AUROC','Slope','ECE'],rows,sur)
    put('distortion','Probability and attribution changes induced by projection alone, alongside a paired proper-score comparison. Attribution change is the within-person sum of absolute changes in survival Shapley values.', ['Model','Month','Coupled minus projected Brier','Projection risk increase','Projection attribution change'],dist,sur)
    rows=[]
    for e,b in idn['budgets'].items():
        rows.append([e,b['lower'],b['upper'],estimate(b['mean_width'],b['width_sampling_ci95']),b['tie_width_contribution'],b['censor_width_contribution'],b['models']['plus_HLA']['stratum_weighted_containment']])
    put('bounds','One-year thoracic failure. The final budget is the unrestricted empirical bound; intermediate rows are sensitivity intervals for mean expected completions. Compatibility is weighted by episodes in compatible development-defined strata, not individual probability coverage.', ['Budget','Lower','Upper','Mean width [95% CI]','Ties','Censoring','HLA stratum compatibility'],rows,clin)
    rows=[]
    for q in clinical['lab_intervals'].values():
        for h,b in q['targets'].items():
            for k,label in [('fixed_width','Fixed'),('local_rate_times_elapsed','Local scale')]:
                z=b[k];rows.append([h,label,z['calibration_people'],cp(z['simultaneous_person_coverage']),ci(z['patient_macro_coverage']),ci(z['patient_macro_width'])])
    put('labs90','Thoracic creatinine, nominal 90% intervals. Width is in source concentration units; all-episodes coverage and mean within-person coverage are different estimands.', ['Query','Interval','Calibration n','All episodes covered','Patient-macro coverage','Patient-macro width'],rows,clin)
    tab['assays']=tables()['assays']
    return tab


def render(version='v3'):
    if version not in ('v2','v3','v4'):raise ValueError('unknown edition')
    source={'v4':'Manuscript_v4_Source.md.in','v3':'Manuscript_v3_Source.md.in','v2':'Manuscript_Source.md.in'}[version]
    src=(DOC/source).read_text(encoding='utf8');blocks=re.split(r'\n\s*\n',src.strip());title=blocks.pop(0).removeprefix('# ')
    if version=='v4':
        import sys
        sys.path.insert(0,str(HERE));from v4_publication import tables as make_v4
        tab=make_v4(artifact,number,estimate)
    else:tab=publication_tables() if version=='v3' else tables()
    bib=bibliography();cited=[];figs=[];used=[];sections=0
    md=['# '+title];lt=[r'\documentclass[11pt,onecolumn,journal]{IEEEtran}',r'\usepackage[T1]{fontenc}',r'\usepackage{amsmath,amssymb,booktabs,graphicx,adjustbox,placeins,hyperref}',r'\hypersetup{hidelinks}',r'\begin{document}',r'\title{'+tex(title)+'}',r'\author{}',r'\maketitle']
    def inline(s,latex):
        s=re.sub(r'\{\{([^{}]+)\}\}',lambda m:token(m[1]),s);parts=[]
        for q in re.split(r'(\$[^$]+\$|\[@[\w,-]+\]|<https?://[^>]+>)',s):
            if q.startswith('[@'):
                keys=q[2:-1].split(',');refs=[]
                for k in keys:
                    if k not in bib or not all(bib[k].get(z) for z in ('link','title','year')): raise ValueError('missing verified citation '+k)
                    if k not in cited: cited.append(k)
                    refs.append('['+str(cited.index(k)+1)+']('+bib[k]['link']+')')
                parts.append(r'\cite{'+','.join(keys)+'}' if latex else ', '.join(refs))
            elif q.startswith('<http'): parts.append(r'\url{'+q[1:-1]+'}' if latex else q)
            elif q.startswith('$'): parts.append(q)
            else: parts.append(tex(q) if latex else q)
        return ''.join(parts)
    for block in blocks:
        if block.startswith('## '):
            title=block[3:];md.append('## '+ROMAN[sections]+'. '+title);sections+=1;lt.append(r'\FloatBarrier\section{'+tex(title)+'}')
        elif block.startswith('### '):
            md.append(block);lt.append(r'\subsection{'+tex(block[4:])+'}')
        elif block.startswith('@abstract '):
            md.append('**Abstract.** '+inline(block[10:],False));lt.append(r'\begin{abstract}'+inline(block[10:],True)+r'\end{abstract}')
        elif block.startswith('@eq '):
            math=block[4:];md.append('$$\n'+math+'\n$$');lt.append(r'\begin{equation}'+math+r'\end{equation}')
        elif block.startswith('@table '):
            k=block.split()[1];caption,cols,rows,ids=tab[k];used.append(k);n=ROMAN[len(used)-1]
            md.append('**Table '+n+'. '+caption+'**\n\n'+'\n'.join('| '+' | '.join(row)+' |' for row in [cols,['---']*len(cols),*rows])+'\n\nSource: '+', '.join(f'[{i}.json](../06_Experiments/Unified/results/{i}.json)' for i in ids)+'.')
            def cell(s):
                if ' [' in s and s.endswith(']'):
                    a,b=s.split(' [',1);return r'\shortstack[l]{'+tex(a)+r'\\{['+tex(b)+'}}'
                return tex(s)
            data='\n'.join(' & '.join(cell(s) for s in row)+r' \\' for row in rows)
            lt.append('\n'.join([r'\begin{table}[!htbp]\centering\small',r'\caption{'+tex(caption)+'}',r'\begin{adjustbox}{max width=\linewidth}',r'\begin{tabular}{@{}'+'l'*len(cols)+r'@{}}\toprule',' & '.join(tex(s) for s in cols)+r' \\ \midrule',data,r'\bottomrule\end{tabular}\end{adjustbox}',r'\par\footnotesize Source: '+', '.join(r'\texttt{'+tex(i+'.json')+'}' for i in ids)+'.',r'\end{table}']))
        elif block.startswith('@figure '):
            name,caption=block[8:].split(' | ',1);path='../07_Results/Figures/Unified_'+name;figs.append(name)
            for ext in ['png','svg']:
                if not (DOC/(path+'.'+ext)).is_file(): raise FileNotFoundError(path+'.'+ext)
            md.append('!['+caption+']('+path+'.png)\n\n**Figure '+str(len(figs))+'.** '+caption+' [Vector figure]('+path+'.svg).')
            lt.append(r'\begin{figure}[!htbp]\centering\includegraphics[width=.91\linewidth]{'+path+r'.png}\caption{'+tex(caption)+r'}\end{figure}')
        elif block.startswith('@'): raise ValueError('unrecognized template directive')
        else: md.append(inline(block,False));lt.append(inline(block,True))
    if len(used)!=len(tab) or set(used)!=set(tab): raise ValueError('unrendered or repeated result table')
    md.append('## References\n\n'+'\n'.join(f'{i}. [{bib[k]["title"]}]({bib[k]["link"]}). {bib[k].get("journal", bib[k].get("booktitle", ""))}, {bib[k]["year"]}. BibTeX: `{k}`.' for i,k in enumerate(cited,1)))
    lt+= [r'\FloatBarrier\bibliographystyle{IEEEtran}',r'\bibliography{../09_References/References}',r'\end{document}']
    return {'md':'\n\n'.join(md)+'\n','tex':'\n\n'.join(lt)+'\n'}, {'tables':len(used),'figures':len(figs),'citations':len(cited)}


def main():
    import hashlib
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['check','save','publish-v3','publish-v4']);a=parser.parse_args()
    # Keep the existing living edition checkable during the long experiment. A prefix
    # is used only for edition routing; neither a missing result nor a byte mismatch passes.
    current=(DOC/'Manuscript_Draft.md').read_text(encoding='utf8').splitlines()[0]
    edition='v4' if a.mode=='publish-v4' or (HERE/'V4_ARTIFACTS.sha256').is_file() or current=='# Dual-Regime Geometry, Spectral Rashomon Identifiability, and Shift-Adaptive Conformal Surveillance for Longitudinal Renal Risk' else 'v3'
    docs,stats=render(edition)
    if a.mode=='publish-v4':
        frozen={'md':'f1783c2d8945de6148ea72dbd556c46ee59a5e507ac78e6c68c1efb472470796','tex':'7c6d6a62a27d2494057bd8f14c7289c8d017f2ba3edf6fa5aa97f43cc02a1eee'}
        for ext,v in docs.items():
            old=(DOC/('Manuscript_v3.'+ext)).read_bytes();f=DOC/('Manuscript_Draft.'+ext)
            if hashlib.sha256(old).hexdigest()!=frozen[ext] or f.read_bytes() not in (old,v.encode('utf8')):raise ValueError('unverified draft or archive; refusing promotion')
        for ext,v in docs.items():
            f=DOC/('Manuscript_Draft.'+ext);raw=v.encode('utf8')
            if f.read_bytes()!=raw:f.write_bytes(raw)
    # Only the two explicitly named living drafts may advance, after a verified v2 backup.
    # The experiment result/figure contract is never touched by this renderer.
    if a.mode=='publish-v3':
        frozen={'md':'35d4c164cad76692f44d8f5b0e3ebcb8c967d9522488407c6d2aacdfeea2a258','tex':'e12cb06ae8b499bfc7e7a4f80832b26231f84b40cfeb9620419ccd29cee797e9'}
        prior,_=render('v2');old={k:v.encode('utf8') for k,v in prior.items()}
        for ext,raw in old.items():
            f=DOC/('Manuscript_Draft.'+ext);archive=DOC/('Manuscript_v2.'+ext)
            if hashlib.sha256(raw).hexdigest()!=frozen[ext] or f.read_bytes() not in (raw,docs[ext].encode('utf8')) or (archive.exists() and archive.read_bytes()!=raw):raise ValueError('nonmatching draft predecessor or archive; refusing to overwrite')
        for ext,raw in old.items():
            archive=DOC/('Manuscript_v2.'+ext)
            if not archive.exists():
                with archive.open('xb') as out:out.write(raw)
        for ext,content in docs.items():
            f=DOC/('Manuscript_Draft.'+ext)
            if f.read_bytes()==old[ext]:f.write_bytes(content.encode('utf8'))
    for ext,content in docs.items():
        f=DOC/('Manuscript_Draft.'+ext);raw=content.encode('utf8')
        if a.mode=='save' and not f.exists():
            with f.open('xb') as out: out.write(raw)
        if not f.is_file() or f.read_bytes()!=raw: raise ValueError('missing or different manuscript (not overwritten): '+f.name)
    if edition=='v4':
        from v4_publication import audit_numeric_rows,source_numbers,tables as result_tables
        total=0;tables_=result_tables(artifact,number,estimate)
        for _,_,rows,names in tables_.values():
            lexical=set(v for src in names for v in source_numbers(artifact(src),Number));total+=audit_numeric_rows(rows,lexical,docs)
        stats['audited_table_number_occurrences_per_format']=total
    print(json.dumps({'mode':a.mode,'edition':edition,**stats,'formats':list(docs)}))


if __name__=='__main__': main()
