"""All numerical cells come from the lexically decoded result, never a retyped float."""
IDS=('renal_esrd_v4','simplex_duality_v4','rashomon_spectral_v4','conformal_survival_v4')


def audit_numeric_rows(rows,source_tokens,docs):
    """Independent lexical audit: refuse a changed value in either manuscript format."""
    import re
    num=r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?';checked=0
    # Normalize only rendering syntax, not digits or decimal precision.
    clean_tex=docs['tex'].replace(r'\shortstack[l]{','').replace(r'\\{[',' [').replace(']}}',']')
    for row in rows:
        md='| '+' | '.join(row)+' |'
        if md not in docs['md']:raise ValueError('Markdown differs from sourced row')
        for cell in row:
            if not re.match(r'^[-+.\d]',cell):continue
            matches=re.findall(num,cell)
            if not matches:continue
            if not set(matches)<=source_tokens:raise ValueError('table cell contains an unsourced numeric token')
            checked+=len(matches)
        # Match the complete row rather than accepting a number found elsewhere.
        lt=' & '.join(s.replace('_',r'\_').replace('>',r'\textgreater{}').replace('<',r'\textless{}') for s in row)+r' \\'
        if lt not in clean_tex:raise ValueError('LaTeX differs from sourced row')
    return checked


def source_numbers(v,number_type):
    import re
    if isinstance(v,number_type):yield str(v)
    elif isinstance(v,dict):
        for key,z in v.items():
            if re.fullmatch(r'\d+',key):yield key
            yield from source_numbers(z,number_type)
    elif isinstance(v,list):
        for z in v:yield from source_numbers(z,number_type)


def tables(artifact,number,estimate):
    renal,simplex,geo,surv=IDS;r=artifact(renal);s=artifact(simplex)['cohorts'];g=artifact(geo);u=artifact(surv)['cohorts'];tab={}
    def ci(z):
        a=z.get('estimate',z.get('mean'));return estimate(a,z['ci95']) if a is not None and z['ci95'] is not None else 'Not estimable'
    def rng(v):
        x=[a for a in v if a is not None];return number(min(x,key=float))+' to '+number(max(x,key=float)) if x else 'Not estimable'
    def put(key,caption,head,rows,src):tab[key]=(caption,head,rows,[src])
    rows=[]
    for h,d in r['flow']['horizons'].items():rows.append([h,*[number(d[k]) for k in ('primary_events','competing','same_day_ties','early_censored','documented_negative_events')]])
    put('flow','Recorded outcomes and ascertainment by horizon. Ties are included among competing events, not among primary events. The last column requires a documented joint negative before index.',['Days','Primary','Competing','Ties','Early censor','Strict-subset events'],rows,renal)
    rows=[];gr=[]
    for h in ['365','1095','1825']:
        d=r['risk']['horizons'][h]
        for name,m in d['models'].items():rows.append([h,name,ci(m['auc']),ci(m['brier']),ci(m['drift'])]);
        for k,m in d['conditional_sensitivity'].items():gr.append([h,k,number(m['episode_mean_low']),number(m['episode_mean_high']),ci(m['patient_macro_width']),', '.join(map(number,d['sharp_empirical_marginal']))])
    put('risk','Recipient-disjoint performance for recorded ESRD; intervals resample recipients, holding predictions fixed. HLA is a separate as-if-available analysis.',['Days','Inputs','IPCW AUROC','IPCW Brier','Predicted minus observed'],rows,renal)
    put('gamma','Conditional completion sensitivity versus the observed marginal completion interval. Width is first averaged within a patient.',['Days','Gamma','Mean low','Mean high','Patient width','Sharp marginal endpoints'],gr,renal)
    rows=[];sets=[]
    for direction,d in r['transport'].items():
        for k,m in d['models'].items():rows.append([direction,k,ci(m['auc']),ci(m['brier']),ci(m['relative_drift'])])
        for k,z in d['sets'].items():sets.append([direction,k,number(z['people']),ci(z['mean_set_size']),number(z['coverage_lower']['coverage']),number(z['coverage_upper']['coverage'])])
    put('transfer','Five-year transport between measurement phenotypes, with no overlapping patients. Relative drift is predicted / observed minus one.',['Source to target','Model','AUROC','Brier','Relative drift'],rows,renal)
    put('sets','Binary label sets under incomplete outcome ascertainment. The coverage endpoints bracket empirical label coverage, not confidence in an individual risk.',['Direction','Calibration','People','Mean set size','Coverage low','Coverage high'],sets,renal)
    rows=[]
    for h in ['365','730','observed_gap']:
        d=r['creatinine'][h]
        for k,v in d['methods'].items():rows.append([h,k,number(d['test_people']),ci(v['coverage']),ci(v['width']),ci(d['paired']['Fixed'][k]['width']) if k!='Fixed' else 'Reference'])
    put('creat','Conformal creatinine intervals conditional on an observed target. Coverage and width weight patients equally; width differences use identical patients.',['Query','Method','People','Coverage','Width (mg/dL)','Width minus fixed'],rows,renal)
    rows=[];rr=[]
    for k,v in s.items():
        for block,z in v['blocks'].items():
            x=z['methods']['selected']['TV'];rows.append([k,block,number(z['people']),ci(x['loss']),ci(x['minus_LOCF']),ci(x['minus_Power_TV'])]);
        z=v['regions']['TV'];local=z['methods']['local']['all'];rr.append([k,number(z['cal_people']),ci(z['methods']['constant']['all']['macro_radius']),ci(local['macro_radius']),ci(z['local_minus_constant_radius']),estimate(local['simultaneous']['coverage'],local['simultaneous']['exact_ci95'])]);
    put('geometry','Nested selection under total variation. Full family-specific losses, Hellinger, and all paired v2 contrasts are in the aggregate supplement.',['Assay/clock','Pairs','People','TV','Minus persistence','Minus v3'],rows,simplex)
    put('regions','Split-conformal TV balls for all eligible visits of an exchangeable patient. Width is a radius.',['Assay/clock','Cal. people','Constant radius','Local radius','Paired change','All-pair coverage'],rr,simplex)
    rows=[]
    for k,z in g['performance']['models'].items():rows.append([k,ci(z['auc']),ci(z['brier']),ci(z['ece']),ci(g['performance']['paired_difference'][k]['auc']) if k!='nine_selected' else 'Reference'])
    put('diagnosis','Concurrent miRNA diagnostic classes only. Each candidate family has its own grouped inner selection; Platt uses development predictions only.',['Panel and fit','AUROC','Brier','ECE','AUROC minus selected nine'],rows,geo)
    rows=[];st=[]
    for k,z in g['series'].items():
        fs=z['folds'];rows.append([k,number(z['fit_features']),rng([v['condition_H'] for v in fs]),rng([v['finite_logit_spread'] for v in fs]),rng([v['ellipsoid_width'] for v in fs]),rng([v['witness_max_error'] for v in fs])]);
        for unit in ('single','correlation_clusters','leading_projected_features','trailing_projected_features','spectral_blocks'):
            vals=[v['positive_weight_perturbation_stability' if k=='RNA_screened' else 'stability'][unit] for v in fs];st.append([k,unit,rng([v['tau'] for v in vals]),rng([v['jaccard'] for v in vals])])
    put('spectral','Ranges across analysis folds, not sampling intervals. A finite AUROC-selected ensemble need not attain, or lie inside, the quadratic certificate.',['Panel','Fit dimensions','Condition number','Finite centered-logit spread','Quadratic width','Witness error'],rows,geo)
    put('stability','Within-fold agreement on the same inputs; values are ranges across folds. RNA uses only positive-weight perturbations, not a patient diagnostic test.',['Panel','Explanation unit','Kendall tau-b','Top-set Jaccard'],st,geo)
    rows=[];er=[]
    for k,v in u.items():
        for model in ('raw','coupled'):
            for target in ('80','90'):
                for kind in ('conservative','estimated_IPCW','safeguarded'):
                    z=v['bounds'][model][target][kind];rows.append([k,model,target,kind,ci(z['mean_lower_time']),ci(z['IPCW_coverage_supported']),ci(z['informative_fraction'])])
        for var,curve in v['explanations']['coupled']['perturbation_delta_survival'].items():
            for h,d in curve.items():er.append([k,var,h,ci(d) if d is not None else 'Not estimable',ci(v['explanations']['coupled']['survival_SHAP'][var][h]['absolute'])])
    put('survival','Patient-specific lower time (UAE: months; thoracic: days). Censor-adjusted coverage is an estimate on supported observations, not a distribution-free guarantee for the IPCW arm.',['Cohort','Hazards','Nominal %','Construction','Mean time','Adjusted coverage','Fraction positive'],rows,surv)
    put('explanations','Time-indexed sensitivity of the coupled model under prespecified observed-input changes. No drugs were assigned and no immutable input was changed.',['Cohort','Variable','Horizon','Change in event-free probability','Mean absolute survival SHAP'],er,surv)
    return tab
