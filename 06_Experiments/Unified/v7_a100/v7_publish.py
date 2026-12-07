import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'05_Implementation'))

from v6_pan_optn.archives import sha256
from v7_sota.release import (FAMILIES, HERE, ROOT, fingerprint, renal_public_gates, validate_receipt,
                            verify_frozen, write_publication_manifest)
from v8_renal.lanes import approved_private_root, unsynced_path


COMPOSITION = ('Gut','Oral','Yozgat_phase','Yozgat_week')
DIAGNOSIS = ('GSE131179','GSE230858','GSE275824')
PALETTE = ('#2a78d6','#eb6834','#1baf7a')


def _text(value):
    if value is None:
        return '--'
    if isinstance(value,float):
        return f'{value:.6f}'
    return str(value)


def _tex(value):
    mapping = {'_':r'\_','%':r'\%','&':r'\&','#':r'\#','$':r'\$','{':r'\{','}':r'\}',
               '\\':r'\textbackslash{}','^':r'\textasciicircum{}','~':r'\textasciitilde{}','–':'--','−':'-'}
    return ''.join(mapping.get(c,c) for c in _text(value))


def _table(md,tex,title,heads,rows):
    if not rows:
        return
    def as_md(r):
        return '| '+' | '.join(_text(x).replace('|','\\|') for x in r)+' |'
    md.extend(('',f'## {title}','',as_md(heads),as_md(['---']*len(heads)),*(as_md(r) for r in rows)))
    def as_tex(r):
        return ' & '.join(_tex(x) for x in r)+r' \\'
    tex.extend((r'\begin{table}[t]',r'\caption{'+_tex(title)+'}',r'\centering\scriptsize',
                r'\begin{tabular}{l'+'r'*(len(heads)-1)+'}',r'\toprule',as_tex(heads),r'\midrule',
                *(as_tex(r) for r in rows),r'\bottomrule',r'\end{tabular}',r'\end{table}',''))


def _plot(dest, stem, labels, series, title, xaxis):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    import numpy as np

    bg = '#fcfcfb'
    with plt.rc_context({'font.size':10,'svg.hashsalt':'pan-optn-v7','axes.facecolor':bg,'figure.facecolor':bg}):
        fig,ax = plt.subplots(figsize=(6.2,2.0+.36*len(labels)),layout='constrained')
        idx = np.arange(len(labels))
        offsets = np.linspace(-.19,.19,len(series))
        for i,((name,data),offset) in enumerate(zip(series.items(),offsets)):
            ax.scatter(data,idx+offset,s=42,marker=('o','s','D')[i],color=PALETTE[i],edgecolor='#0b0b0b',linewidth=.35,label=name,zorder=3)
        ax.set(yticks=idx,yticklabels=labels,xlabel=xaxis,title=title,xlim=(0,1),ylim=(len(labels)-.5,-.5))
        ax.tick_params(length=0,pad=6,colors='#52514e')
        ax.grid(axis='x',color='#dededb',linewidth=.55,zorder=0)
        ax.spines[['top','left','right']].set_visible(False)
        ax.spines['bottom'].set_color('#b0afab')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncols=len(series),frameon=False,fontsize=9)
        for ext in ('png','svg'):
            fig.savefig(dest/(stem+'.'+ext),dpi=180,metadata={'Date':None} if ext=='svg' else {'Software':'Pan-OPTN v7'})
        plt.close(fig)


def publish(public,dest,accelerator=False):
    if public['scope']!='public':
        raise ValueError('the public publisher does not render private receipts')
    validate_receipt(public)
    dest = Path(dest)
    cohorts = public['cohorts']
    measured = {n:r for n,r in cohorts.items() if r['status']=='measured'}
    comp = {n:measured[n] for n in COMPOSITION if n in measured}
    diag = {n:measured[n] for n in DIAGNOSIS if n in measured}
    md = ['# Pan-OPTN v7 public CPU evidence','',f"Receipt: **{public['status']}**; {len(measured)} measured cohorts.",
          '', 'Private registry results are not included.','',
          'Restricted accelerator evidence is rendered separately.' if accelerator else '**[A100 EXECUTION PENDING]**']
    tex = ['% Aggregate public CPU receipt only.']
    point, cover, displacement, other_coverage, timing, memory = [],[],[],[],[],[]
    for n,r in comp.items():
        p,l = r['all_ordered'],r['loco']
        point.append((n,p['matched_v4_tv'],p['matched_v6_tv'],p['v7_tv']))
        cover.append((n,l['radius_mean'],f"{l['exact_covered']}/{l['components']}",f"{l['envelope_covered']}/{l['components']}"))
        displacement.append((n,l['displacement_mean'],l['uncapped_calibration_mean'],f"{l['unit_radius_pairs']}/{p['pairs']}"))
        if 'cross_conformal' in r:
            s,e = r['split'],r['cross_conformal']
            other_coverage.append((n,s['radius_mean'],f"{s['covered']}/{s['components']}",e['radius_mean'],f"{e['covered']}/{e['components']}"))
            memory.append((n,f"{l['scalar_workspace_bytes']/1e6:.3f}",f"{l['accounted_workspace_upper_bound_bytes']/1e6:.3f}",
                           f"{r['resources']['process_peak_rss_since_start_bytes']/1e6:.1f}"))
            perf = r['timing']
            timing.append((n,*(f"{t:.2f}" for t in (r['resources']['source_seconds'],perf['fit_seconds'],
                            perf['scoring_seconds'],perf['matched_comparator_seconds']))))
    _table(md,tex,'Person-macro forecast error (total variation)',('Cohort','v4','v6','v7'),point)
    _table(md,tex,'Matched day 5 to day 6 forecast error',('Cohort','v4 TV','v6 TV','v7 TV','v7−v6 95% CI'),
           [(n,z['matched_v4_tv'],z['matched_v6_tv'],z['v7_tv'],tuple(z['delta_v6_ci95']))
            for n,r in comp.items() if 'day5_to_day6' in r and 'v7_tv' in (z:=r['day5_to_day6'])])
    _table(md,tex,'Paired all-ordered TV differences',('Cohort','v7−v4 95% CI','v7−v6 95% CI'),
           [(n,tuple(z['delta_v4_ci95']),tuple(z['delta_v6_ci95'])) for n,r in comp.items() for z in [r['all_ordered']]])
    _table(md,tex,'Simultaneous composition coverage and envelope radii',('Cohort','Radius','Exact','Envelope'),cover)
    _table(md,tex,'Split rank versus empirical grouped coverage',('Cohort','Split r','Split n/N','Emp. r','Emp. n/N'),other_coverage)
    _table(md,tex,'Composition envelope diagnostics',('Cohort','Displacement','Uncapped cal.','At cap'),displacement)
    _table(md,tex,'Composition time by stage (seconds)',('Cohort','Load','Fit','Score','v4/v6'),timing)
    _table(md,tex,'Composition memory accounting (decimal MB)',('Cohort','LOCO scalars','Accounted','Process peak'),memory)
    d = [(n,r['auc']['c5_logistic'],r['auc']['v6'],r['auc']['v7'],r['brier']['v7']) for n,r in diag.items()]
    _table(md,tex,'Grouped diagnostic discrimination and v7 calibration error',('Accession','C=5','v6 AUC','v7 AUC','v7 Brier'),d)
    loss = [(n,*(r['component_weighted_log_loss'][k] for k in ('c5_logistic','v6','v7')),
             min((f['min_oof_training_people'] for f in r['fold_meta_fits'] if 'min_oof_training_people' in f),default=None))
            for n,r in diag.items() if 'component_weighted_log_loss' in r]
    _table(md,tex,'Component-weighted diagnostic log loss',('Accession','C=5','v6','v7','Min. fit n'),loss)
    _table(md,tex,'Grouped diagnostic Brier score',('Accession','C=5','v6','v7'),
           [(n,*(r['brier'][k] for k in ('c5_logistic','v6','v7'))) for n,r in diag.items()])
    _table(md,tex,'Paired diagnostic differences versus v6',('Accession','AUROC 95% CI','Brier 95% CI','Log loss 95% CI'),
           [(n,*(tuple(r[k]['v6']) for k in ('paired_delta_ci95','paired_brier_delta_ci95','paired_log_loss_delta_ci95')))
            for n,r in diag.items() if 'paired_brier_delta_ci95' in r])
    control = []
    if 'UCI_CKD' in measured:
        q = measured['UCI_CKD']
        control.append(('UCI_CKD',q['ridge_auc'],q['boost_auc'],None))
    if 'UAE' in measured:
        q = measured['UAE']
        risk = q['matched_v6']['risk'].get('60',{})
        control.append(('UAE at 60 mo.',risk.get('ridge',{}).get('auc'),risk.get('boost',{}).get('auc'),q['v7_ipcw60']['auc']))
        names = {'coarsened':'Coarsened split','coarsened_quantile':'Coarsened quantile','dr_cs':'DR symmetric',
                 'dr_cs_asymmetric':'DR asymmetric','dr_cs_lower':'DR lower only','dr_cs_quantile':'DR predictive quantile',
                 'dr_cs_mondrian':'DR Mondrian symmetric','dr_cs_asymmetric_mondrian':'DR Mondrian asymmetric',
                 'dr_cs_lower_mondrian':'DR Mondrian lower only','dr_cs_quantile_mondrian':'DR Mondrian quantile'}
        target = ('Lane','Width (mo.)','Logical lo','Logical hi','Joint lo','Joint hi','DR marginal','Cap-only rows')
        def rows(lanes):
            return [(names.get(name,name),z['mean_band_length'],*z['empirical_coverage_bounds'],*z['simultaneous_coverage_bounds'],
                     z.get('model_assisted_coverage'),z.get('cap_only_rows')) for name,z in lanes.items()]
        _table(md,tex,'UAE restricted event time: distinct coverage lanes',target,rows(q['survival']))
        if 'survival_secondary' in q:
            z = q['survival_secondary']
            _table(md,tex,f"UAE {1-z['alpha']:.0%} secondary coverage (same 60-month horizon)",target,rows(z['lanes']))
        if 'one_sided_comparison' in q:
            c = q['one_sided_comparison']
            one_rows = [('v6 augmented',c['v6_augmented_mean_lower'],*c['v6_augmented_coverage_bounds']),
                        ('v7 DR lower',c['v7_mean_lower'],*c['v7_coverage_bounds_under_v6_record_clock'])]
            if 'v7_mondrian_mean_lower' in c:
                one_rows.append(('v7 DR Mondrian lower',c['v7_mondrian_mean_lower'],*c['v7_mondrian_coverage_bounds_under_v6_record_clock']))
            _table(md,tex,'UAE lower bounds at the same 60-month horizon',('Method','Mean L (mo.)','Logical lo','Logical hi'),one_rows)
            _table(md,tex,'UAE estimated censor support',('DR lane','Supported','Full fallback','Rows'),
                   [(names.get(key,key),z['supported_rows'],z['unsupported_full_bands'],z['rows'])
                    for key,z in q['survival'].items() if 'supported_rows' in z])
    _table(md,tex,'Public control AUROC',('Cohort','Ridge','Boost','v7'),control)
    md.extend(('', '## Unscored public cohorts',''))
    md.extend(f"- **{n}:** {r['reason']}" for n,r in cohorts.items() if r['status']=='blocked')
    md.extend(('', 'Logical coverage bounds are not confidence intervals. The composition coverage unit is a person, not a visit. The empirical grouped lane has no finite-sample CV+ guarantee. Accounted LOCO workspace sums scalar buffers, one pair-chunk payload and the active atlas bank; it excludes common fit arrays and temporary NumPy scratch. Process peak is cumulative since interpreter start. See the JSON receipt for paired uncertainty, support, and exact timings.'))
    (dest/'V7_METRICS.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    (dest/'V7_METRICS.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
    if point:
        _plot(dest,'v7_public_composition',[r[0] for r in point],{k:[r[i] for r in point] for i,k in enumerate(('v4','v6','v7'),1)},
              'Matched public composition forecasts','Mean total variation (lower is better)')
    if d:
        _plot(dest,'v7_public_diagnosis',[r[0] for r in d],{k:[r[i] for r in d] for i,k in enumerate(('C=5 logistic','v6','v7'),1)},
              'Recipient-held-out rejection/MVI classification','AUROC (higher is better)')
    return len(measured)


def publish_renal(public,dest):
    validate_receipt(public)
    if public['scope']!='public':
        raise ValueError('renal public publisher does not render restricted receipts')
    gates = renal_public_gates(public)
    promote = public['status']=='completed' and all(row['pass'] is True for row in gates.values())
    md = ['# Renal-4D: public retrospective CPU evidence','',
          'These outer benchmarks were inspected in earlier phases. A new external split is required for confirmation.',
          '', '**[PENDING A100 EXECUTION]**']
    tex = []
    studies = public['cohorts']
    rows, deltas, decomposition = [],[],[]
    for name in DIAGNOSIS:
        r = studies.get(name,{})
        if r.get('status')!='measured':
            continue
        for method in ('v7','v6','phase2_replay'):
            rows.append((name,'Renal-4D' if method=='v7' else method,r['auc'][method],r['brier'][method],
                         r['component_weighted_log_loss'][method]))
            d = r['auc_decomposition'][method]
            decomposition.append((name,method,d['within_auc'],d['between_auc'],d['within_pairs'],d['between_pairs']))
        for comp in ('v6','phase2_replay'):
            deltas.append((name,comp,*[tuple(r[k][comp]) for k in ('paired_delta_ci95','paired_brier_delta_ci95','paired_log_loss_delta_ci95')]))
    _table(md,tex,'Matched recipient-held-out diagnosis',('Accession','Recipe','AUROC','Brier','Recipient macro log loss'),rows)
    _table(md,tex,'Pooled AUROC pair decomposition',('Accession','Recipe','Within-fold AUC','Between-fold AUC','Within pairs','Between pairs'),decomposition)
    _table(md,tex,'Fixed-fit paired recipient bootstrap (95% intervals)',('Accession','Reference','AUROC','Brier','Log loss'),deltas)
    uae = studies.get('UAE',{})
    if uae.get('status')=='measured':
        match = uae['matched_v6']['risk']['60']['ridge']
        p = uae['paired_ridge_60']
        m = uae['mondrian_high_risk']
        _table(md,tex,'UAE at 60 elapsed months',('Recipe','IPCW AUROC','IPCW HT Brier'),
               [(n,v['auc'],v['ipcw_brier']) for n,v in [('Renal-4D',uae['v7_ipcw60']),('Ridge',match)]])
        md.extend(('', f"Paired candidate minus Ridge: AUROC CI {p.get('auc_ci95')}; Brier CI {p.get('brier_ci95')}. "
                      f"The Brier non-inferiority margin is {p['noninferiority_margin']}. "
                      f"High-risk cap-only rows: {m['high_risk_cap_only_rows']} of {m['high_risk_rows']}."))
        _table(md,tex,'UAE restricted-time intervals (90% target)',('Lane','Mean width (months)','Logical coverage bounds','Cap-only rows'),
               [(k,z['mean_band_length'],tuple(z['empirical_coverage_bounds']),z['cap_only_rows']) for k,z in uae['survival'].items()])
    uci = studies.get('UCI_CKD',{})
    if uci.get('status')=='measured':
        md.extend(('', 'UCI CKD is an audit and unchanged cross-sectional v6 control, not an independent renal prognosis test.'))
    md.extend(('', '## Cohort status', '', *(f"- {n}: {r['status']}"+ (f" ({r['reason']})" if r['status']=='blocked' else '')
                                           for n,r in studies.items())))
    result = 'PASS (retrospective artifact only)' if promote else 'NO-GO — staging only'
    decisions = ['# Renal-4D: public promotion gates','',f'**{result}**','',
                 'A pending or blocked gate does not count as a pass. No clinical or prospective claim is promoted.','']
    _table(decisions,[], 'Locked checks',('Gate','Status','Observed','Threshold','Paired 95% CI'),
           [(k,'PASS' if v['pass'] is True else 'FAIL' if v['pass'] is False else 'PENDING',
             v.get('observed'),v.get('threshold'),v.get('ci95')) for k,v in gates.items()])
    for name,body in (('V8_METRICS.md',md),('V8_GATES.md',decisions)):
        path = dest/name
        if path.exists() or path.is_symlink():
            raise ValueError('refusing to overwrite a staged report')
        path.write_text('\n'.join(body)+'\n',encoding='utf-8')
    return sum(r['status']=='measured' for r in studies.values())


def _load(path):
    return validate_receipt(json.loads(path.read_text(encoding='utf-8')))


def _private_comparison(v6,a100):
    if v6['stage']!='a100' or v6['status']!='completed' or a100['status']!='completed':
        raise ValueError('both accelerator receipts must be complete for matched accelerator publication')
    inputs = sorted(p['sha256'] for p in v6['audit']['archives']['parts'])
    if (inputs!=a100['verification']['input_identity']['archive_sha256'] or
            v6['configuration']['seeds']!=a100['configuration']['seeds'] or not a100['environment']['bf16_verified']):
        raise ValueError('accelerator comparison does not have common inputs, seeds and BF16 evidence')
    out = []
    for n in FAMILIES[:-1]:
        a,b = v6['cohorts'][n],a100['cohorts'][n]
        if a['n']!=b['n'] or a['components']!=b['components']:
            raise ValueError('accelerator sample denominator is not matched')
        for h in a['ensemble']['risk'].keys() & b['risk'].keys():
            old = a['ensemble']['risk'][h]['neural']
            new = b['risk'][h]['ensemble']
            if any(old[k]!=new[k] for k in ('n','cases','controls','unknown')):
                raise ValueError('accelerator horizon support mismatch')
            out.append((n,h,old['auc'],new['auc'],old['ipcw_brier'],new['ipcw_brier']))
    return out


PARTIAL_BANNER = '[PARTIAL PRIVATE DIAGNOSTIC — NOT PROMOTABLE]'


def _private_report(dest,receipts,reference,allow_partial=False):
    md = ['# Pan-OPTN v7 restricted aggregate supplement','',
          'Keep this supplement in the approved work directory. Counts are not authorized for synced publication.']
    if allow_partial:
        md = md[:2] + [PARTIAL_BANNER] + md[2:]
    tex = ['% Restricted registry aggregate supplement only.']
    for rec in receipts:
        stage, cohort = rec['stage'].upper(),rec['cohorts']
        risk, labs = [], []
        for k in FAMILIES:
            a = cohort.get(k,{})
            if a.get('status')=='blocked':
                risk.append((k,'--','blocked','--','--'))
                continue
            for h,v in a.get('risk',{}).items():
                risk.append((k,h,v['ridge']['auc'],v['boost']['auc'],v['ensemble']['auc']))
            for endpoint,v in a.get('lab_intervals',{}).get('ensemble',{}).items():
                for method,q in v['metrics'].items():
                    labs.append((a.get('lab_target_map',{}).get(endpoint,k+' '+endpoint),method,q['width_mg_dl'],q['simultaneous_coverage']))
        _table(md,tex,stage+' matched registry AUROC (kidney first)',('Family','Days','Ridge','Boost','v7'),risk)
        _table(md,tex,stage+' recorded laboratory calibration',('Target','Method','mg/dL','Component cov.'),labs)
        clock = rec.get('audit',{}).get('auxiliary_clocks',{})
        _table(md,tex,stage+' auxiliary clock admission',('Table','Origin','Admitted','Quarantined'),
               [(n.replace('THORACIC_',''),a,c['admitted'],c['quarantined']) for n,v in clock.items() for a,c in v['counts'].items()])
        cni = cohort.get('thoracic_cni',{}).get('primary_365_day_composite',{})
        _table(md,tex,stage+' CNI composite sensitivity',('Gamma','Lower','Upper'),
               [(q['gamma'],q['lower'],q['upper']) for q in cni.get('dvds',{}).get('curve',[])])
        recovery = cohort.get('recovery',{}).get('sensitivity',{})
        if 'manski_sample' in recovery:
            md.append(f"\n{stage} recovery: Manski interval {_text(recovery['manski_sample'][0])} to {_text(recovery['manski_sample'][1])}; see receipt for the distinct overlap curve.")
        md.extend(('',f"{stage}: {rec['status']}."))
    if reference:
        a100 = next(r for r in receipts if r['stage']=='a100')
        _table(md,tex,'Matched A100 five-seed ensembles',('Family','Days','v6 AUC','v7 AUC','v6 Brier','v7 Brier'),_private_comparison(reference,a100))
    (dest/'V7_REGISTRY_METRICS.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    (dest/'V7_REGISTRY_METRICS.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')


def _publish_ablation(dest,receipt):
    a = receipt.get('ablation')
    if receipt['verification']['run_kind']!='registry_fit' or a is None:
        raise ValueError('no fitted three-arm ablation evidence in this receipt')
    md = ['# Restricted Renal-4D ablation','',f"**{a['status'].upper()} — retrospective**",'']
    md.extend(f'- {arm}: {status}' for arm,status in a['arms'].items())
    rows = [(arm,n,r['auc_delta'],r['auc_ci95'],r['brier_delta'],r['brier_ci95'],r['verdict'])
            for arm,v in a.get('contrasts_vs_balanced',{}).items() for n,r in v.items()]
    _table(md,[],'Paired comparisons vs balanced',('Arm','Renal endpoint','Delta AUROC','95% CI','Delta Brier','95% CI','Verdict'),rows)
    if 'reason' in a:
        md.extend(('',a['reason']))
    (dest/'V8_ABLATION.md').write_text('\n'.join(md)+'\n',encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description='Stage public Renal-4D reports or render strictly private supplements')
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--public',type=Path)
    inputs.add_argument('--registry-cpu',type=Path)
    inputs.add_argument('--a100',type=Path)
    inputs.add_argument('--aux-ablation',type=Path)
    p.add_argument('--out-dir',type=Path)
    p.add_argument('--dec8-suite',type=Path,help='run the v8.1 publication suite into this staging directory')
    p.add_argument('--promote',action='store_true',help='copy only a fully passing, current kidney-only public result')
    p.add_argument('--allow-partial-registry',action='store_true')
    a = p.parse_args()
    if a.dec8_suite is not None:
        if a.public is None or a.promote:
            raise ValueError('the Dec-8 suite renders a public receipt snapshot only; promotion stays separate')
        import importlib.util

        suite_spec = importlib.util.spec_from_file_location('v8_publication_suite', HERE/'v8_publication_suite.py')
        suite = importlib.util.module_from_spec(suite_spec)
        suite_spec.loader.exec_module(suite)
        snapshot = a.public.read_bytes()
        staged = suite.stage_public(a.public, a.dec8_suite)
        if staged['copy_sha256'] != __import__('hashlib').sha256(snapshot).hexdigest():
            raise ValueError('staged receipt bytes changed during publication')
        print(json.dumps({'dec8_suite': staged}))
        return
    if a.public is None:
        if a.promote:
            raise ValueError('restricted receipts cannot be promoted to the project')
        source = unsynced_path(a.registry_cpu or a.a100 or a.aux_ablation,ROOT,private_root=approved_private_root(),must_exist=True)
        if source.parent.parent!=approved_private_root().resolve():
            raise ValueError('restricted receipt must be inside its private run directory')
        r = _load(source)
        v = r['verification']
        if r['scope']!='registry-private' or v['run_kind']!='registry_fit' or r['status']=='pending':
            raise ValueError('an admission-only audit or a non-fit receipt cannot be published as a registry result')
        is_ablation = r['configuration'].get('analysis_lane')=='aux_ablation'
        if bool(a.aux_ablation)!=is_ablation or r['stage']!=('a100' if a.a100 else 'cpu'):
            raise ValueError('receipt does not belong to the requested private evaluation lane')
        if not is_ablation and r['status']!='completed' and not a.allow_partial_registry:
            raise ValueError('pass --allow-partial-registry explicitly for a private diagnostic')
        dest = unsynced_path(a.out_dir or source.parent/'publication-v8',ROOT,private_root=source.parent)
        dest.mkdir(parents=False,exist_ok=False,mode=0o700)
        if is_ablation:
            _publish_ablation(dest,r)
        else:
            _private_report(dest,[r],None,allow_partial=r['status']!='completed')
        print('Private report written in its approved run directory')
        return

    source = unsynced_path(a.public,ROOT,must_exist=True)
    if 'pan_optn_private_work' in (x.casefold() for x in source.parts) or source.is_relative_to(approved_private_root().resolve()):
        raise ValueError('public reporting cannot read restricted workspace files')
    snapshot = source.read_bytes()
    r = validate_receipt(json.loads(snapshot))
    if r['scope']!='public':
        raise ValueError('public reporting does not render restricted receipts')
    lane = r['configuration'].get('analysis_lane')
    if a.promote:
        if a.out_dir or lane!='icmr_kidney':
            raise ValueError('only the primary public renal lane has a registered promotion directory')
        current = (fingerprint(),sha256(HERE/'protocol.json'))
        if ((r['configuration']['code_sha256'],r['configuration']['protocol_sha256'])!=current or
            r['status']!='completed' or not all(v['pass'] is True for v in renal_public_gates(r).values())):
            raise ValueError('NO-GO: not all public gates passed with the current locked code and protocol')
        verify_frozen()
        dest = HERE/'v8_publication'
        dest.mkdir(exist_ok=False)
    else:
        dest = unsynced_path(a.out_dir or source.parent,ROOT)
        if 'pan_optn_private_work' in (x.casefold() for x in dest.parts):
            raise ValueError('public outputs cannot occupy the private workspace')
        dest.mkdir(parents=True,exist_ok=True)
    n = publish_renal(r,dest) if lane=='icmr_kidney' else publish(r,dest)
    if a.promote:
        target = dest/'results_cpu_v8_kidney.json'
        with target.open('xb') as stream:
            stream.write(snapshot)
        write_publication_manifest(target,Path(__file__),dest/'publication_manifest.json')
    print(json.dumps({'public_measured':n,'locally_promoted':a.promote}))


if __name__=='__main__':
    main()
