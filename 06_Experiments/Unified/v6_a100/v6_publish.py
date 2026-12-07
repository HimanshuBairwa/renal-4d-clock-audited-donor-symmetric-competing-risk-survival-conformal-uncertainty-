import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'05_Implementation'))

from v6_pan_optn.release import validate_result


DIAG = ('GSE131179','GSE230858','GSE275824')
COMP = ('Gut','Oral','Yozgat_phase','Yozgat_week')
REGISTRY = ('kidney','living','thoracic90','thoracic365','thoracic_transfer','thoracic_cni','liver','recovery')
ENDPOINTS = {'kidney':{'endpoint1':'DGF','lab1':'SCr 6mo','lab2':'SCr 12mo'},
             'living':{'endpoint1':'Donor HTN','lab1':'Donor SCr','lab2':'Recipient SCr'},
             'thoracic90':{'lab1':'Day-730 SCr'},'thoracic365':{'lab1':'Day-730 SCr'}}


def read_stage(path,stage):
    out = validate_result(json.loads(path.read_text(encoding='utf-8')))
    if out['stage']!=stage:
        raise ValueError('cannot substitute CPU results for A100 or the reverse')
    if stage=='a100' and out['status']!='pending':
        proof = out['environment']
        if not proof['bf16_preflight'] or not proof['gpu_name'].startswith('NVIDIA A100'):
            raise ValueError('unverified accelerator artifact')
        seeds = out['configuration']['seeds']
        if len(set(seeds))!=5:
            raise ValueError('unverified five-seed result')
        for name in ('kidney','living','thoracic90','thoracic365','liver'):
            record = out['cohorts'].get(name)
            if record is None or record['status']!='measured':
                if out['status']=='completed':
                    raise ValueError('completed A100 result lacks a required clinical task')
                continue
            if sorted(s['seed'] for s in record['seed_runs'])!=sorted(seeds):
                raise ValueError('incomplete A100 per-task seed ledger')
    return out


def summaries(cpu):
    cohorts = cpu['cohorts']
    diag,comp = [],[]
    for name in DIAG:
        out = cohorts.get(name,{})
        if out.get('status')=='measured':
            diag.append((name,out['people'],out['specimens'],out['v6_auc'],out['matched_ridge_auc']))
    for name in COMP:
        out = cohorts.get(name,{})
        if out.get('status')=='measured':
            s = out['all_ordered']
            comp.append((name,out['people'],s['pairs'],s['v6_tv'],s['matched_v4_tv']))
    return diag,comp


def tables(cpu,gpu):
    diag,comp = summaries(cpu)
    md = ['# v6 verified aggregate tables','',f"CPU status: **{cpu['status']}**. A100 status: **{gpu['status']}**.",'']
    tex = []
    for data,title,one,two,count in [(diag,'Public diagnostic pilot','v6 AUROC','C=5 ridge AUROC','Specimens'),
                                     (comp,'Composition forecast pilot','v6 TV','Matched v4 TV','Ordered pairs')]:
        if not data:
            continue
        md += [f'## {title}','',f'| Cohort | People | {count} | {one} | {two} |','|---|---:|---:|---:|---:|']
        tex += [r'\begin{table}[t]',f'\\caption{{{title}}}',r'\centering\small\setlength{\tabcolsep}{3pt}\begin{tabular}{lrrrr}',r'\toprule',
                f'Cohort & People & {count} & {one} & {two} '+r'\\',r'\midrule']
        for n,p,c,a,b in data:
            md.append(f'| {n} | {p} | {c} | {a:.6f} | {b:.6f} |')
            n = n.replace('_',r'\_')
            tex.append(f'{n} & {p} & {c} & {a:.6f} & {b:.6f} '+r'\\')
        md.append('')
        tex += [r'\bottomrule\end{tabular}\end{table}','']
    blocked = [n for n,v in cpu['cohorts'].items() if v['status']=='blocked']
    md.append('Not scored: '+(', '.join(blocked) if blocked else 'none in this result file')+'.')
    return '\n'.join(md)+'\n','\n'.join(tex)+'\n'


def plot_public(cpu,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    diag,comp = summaries(cpu)
    panels = [(a,t,k) for a,t,k in [(diag,'Diagnostic discrimination','AUROC'),(comp,'Compositional forecasts','Person-macro TV')] if a]
    if not panels:
        return False
    fig,axes = plt.subplots(1,len(panels),figsize=(4.8*len(panels),3.7),squeeze=False,facecolor='#fcfcfb')
    for ax,(rows,title,label) in zip(axes.flat,panels):
        ax.set_facecolor('#fcfcfb')
        y = list(range(len(rows)))
        for i,row in enumerate(rows):
            ax.hlines(i,min(row[3:]),max(row[3:]),color='#9a9996',linewidth=1.,zorder=1)
        ax.scatter([r[3] for r in rows],y,label='v6',color='#2a78d6',s=42,edgecolors='#fcfcfb',linewidths=.8,zorder=3)
        ax.scatter([r[4] for r in rows],y,label='matched reference',color='#eb6834',s=43,marker='s',edgecolors='#fcfcfb',linewidths=.8,zorder=2)
        ax.set(yticks=y,yticklabels=[r[0].replace('_',' ') for r in rows],xlabel=label,title=title,xlim=(0,1))
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e6e5e2')
        ax.invert_yaxis()
        ax.legend(loc='lower center',bbox_to_anchor=(.5,-.36),ncols=2,frameon=False)
        ax.spines[['right','top','left']].set_visible(False)
    fig.tight_layout()
    for ext in ('svg','png'):
        fig.savefig(out/f'public_cpu_comparison.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    return True


def registry_rows(result):
    for name in REGISTRY:
        x = result['cohorts'].get(name)
        if x is None or x['status']!='measured':
            yield name,'--','Status','Blocked' if x is not None else 'Not run',None
            continue
        def study_rows(method, data):
            for h, arms in data['risk'].items():
                for kind,r in arms.items():
                    if kind=='folds':
                        continue
                    label = ' '.join(x for x in (method,kind) if x)
                    for k in ('auc','ipcw_brier','cases','controls','unknown','effective_support'):
                        yield name,label,f'{h}d {k}',r[k],r['n']
            for endpoint,arms in data['binary'].items():
                title = ENDPOINTS.get(name,{}).get(endpoint,endpoint)
                for kind,r in arms.items():
                    label = ' '.join(x for x in (method,kind) if x)
                    for k in ('auc','hajek_brier','cases','controls'):
                        yield name,label,f'{title} {k}',r[k],r['n']
                    if 'mate_evaluation' in r:
                        m = r['mate_evaluation']
                        yield name,label,'Discordant mate accuracy',m['accuracy'],m['discordant_pairs']
            for endpoint,arms in data['lab_intervals'].items():
                title = ENDPOINTS.get(name,{}).get(endpoint,endpoint)
                for branch in ('fixed','cqr'):
                    if method and branch=='fixed':
                        continue
                    r = arms[branch]
                    label = ' '.join(x for x in (method,branch) if x)
                    for k in ('coverage','width_mg_dl','covered_components','n_components'):
                        yield name,label,f'{title} {k}',r[k],r['n']
        if 'comparators' in x:
            yield from study_rows('',x['comparators'])
            yield from study_rows('ensemble',x['ensemble'])
            for s in x['seed_runs']:
                yield from study_rows(f"seed {s['seed']}",s['metrics'])
            for section,block in x['seed_mean'].items():
                for endpoint,metrics in block.items():
                    title = ENDPOINTS.get(name,{}).get(endpoint,endpoint+'d' if section=='risk' else endpoint)
                    for k,v in metrics.items():
                        yield name,'seed mean',f'{title} {k}',v,None
        elif 'risk' in x:
            yield from study_rows('',x)
        elif name=='thoracic_transfer':
            for k,method in [('source_calibrated','source'),('target_calibrated','target')]:
                for metric in ('coverage','width_mg_dl','covered_components','n_components'):
                    yield name,method,f'Day-730 {metric}',x[k].get(metric),x[k].get('n')
        elif name=='thoracic_cni':
            for era,z in [('pooled',x),*x['era_comparisons'].items()]:
                if z is None:
                    continue
                denom = sum(r['eligible_intervals'] for r in z['arms'].values())
                yield name,str(era),'AIPTW TAC minus CSA',z['adjusted_tac_minus_csa'],denom
                for arm,stats in z['arms'].items():
                    for field in ('eligible_intervals','lab_observed','effective_support','ipw_mean_next_scr_change','aiptw_mean_next_scr_change'):
                        count = (denom if field=='aiptw_mean_next_scr_change' else stats['lab_observed']
                                 if field in ('ipw_mean_next_scr_change','effective_support') else stats['eligible_intervals'])
                        yield name,f'{era} {arm}',field,stats[field],count
        elif name=='recovery':
            n = x['recovered']+x['non_recovered']
            for k in ('recovered','non_recovered','kidney_use_recorded','hypothetical_use_lower','hypothetical_use_upper'):
                yield name,'registry census',k,x[k],n
            for k,v in x['propensity'].items():
                if k!='n':
                    yield name,'propensity sample',k,v,x['propensity']['n']
            for source,stats in x['non_recovered_ancillary'].items():
                yield name,source,'linked reported donors',stats['linked_reported_measure_donors'],stats['total_donors']


def _format(v):
    return '--' if v is None else f'{v:.6f}' if isinstance(v,float) else str(v)


def _escape(s):
    special = {'\\':r'\textbackslash{}','_':r'\_','&':r'\&','%':r'\%','#':r'\#','$':r'\$',
               '{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
    return ''.join(special.get(c,c) for c in ' '.join(s.splitlines()))


def registry_tables(stages):
    md = []
    tex = [r'\documentclass{article}',r'\usepackage{booktabs,longtable}',r'\begin{document}',r'\small']
    for stage,data in stages:
        md += ['',f'## {stage}', '', '| Study | Method | Metric | Value | Denominator |','|---|---|---|---:|---:|']
        tex += [f'\\section*{{{stage}}}',r'\begin{longtable}{lp{.18\linewidth}p{.26\linewidth}rr}',
                r'\toprule Study & Method & Metric & Value & Denom. \\ \midrule\endhead']
        for row in registry_rows(data):
            vals = [_format(v) for v in row]
            md.append('| '+' | '.join(vals)+' |')
            tex.append(' & '.join(_escape(s) for s in vals)+r' \\')
        tex += [r'\bottomrule\end{longtable}']
    tex += [r'\end{document}']
    return '\n'.join(md)+'\n','\n'.join(tex)+'\n'


def plot_registry(stages,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    categories = {'auc':'AUROC','width_mg_dl':'Interval width (mg/dL)','coverage':'Coverage',
                  'accuracy':'Mate accuracy','AIPTW TAC minus CSA':'SCr difference (mg/dL)',
                  'hypothetical_use_lower':'Use probability','hypothetical_use_upper':'Use probability',
                  'ipw_overlap_use':'Use probability','recovery_auc':'AUROC'}
    saved = 0
    for stage,data in stages:
        sections = {}
        for name,method,metric,value,_ in registry_rows(data):
            label = categories.get(metric,categories.get(metric.split()[-1]))
            if label is None or value is None or (method.startswith('seed ') and method!='seed mean'):
                continue
            sections.setdefault(name,{}).setdefault(label,[]).append((f'{metric} - {method}',value,method))
        for name,panels in sections.items():
            height = max(2.5,sum(max(1.9,len(rows)*.27+.8) for rows in panels.values()))
            fig,axes = plt.subplots(len(panels),1,figsize=(8,height),squeeze=False,facecolor='#fcfcfb')
            for ax,(unit,rows) in zip(axes.flat,panels.items()):
                y = list(range(len(rows)))
                for i,(_,v,method) in enumerate(rows):
                    main = method.startswith('ensemble') or method=='seed mean'
                    ax.scatter(v,i,color='#2a78d6' if main else '#eb6834',marker='o' if main else 's',s=32)
                ax.set(yticks=y,yticklabels=[r[0].replace('_',' ') for r in rows],xlabel=unit)
                if unit in {'Coverage','AUROC','Mate accuracy','Use probability'}:
                    ax.set_xlim(0.,1.)
                ax.grid(axis='x',color='#e6e5e2')
                ax.invert_yaxis()
            fig.suptitle(f'{stage} - {name}')
            fig.tight_layout()
            stem = 'registry_'+data['stage']+'_'+name
            for ext in ('png','svg'):
                fig.savefig(out/f'{stem}.{ext}',dpi=150,bbox_inches='tight')
            plt.close(fig)
            saved += 1
    return saved


def check_registry_provenance(cpu,a100):
    def measured(d):
        return any(d['cohorts'].get(k,{}).get('status')=='measured' for k in REGISTRY)
    if not (measured(cpu) and measured(a100)):
        return
    def stamp(d):
        cfg = d.get('configuration',{})
        parts = d.get('audit',{}).get('archives',{}).get('parts',[])
        return cfg.get('protocol_sha256'),cfg.get('code_sha256'),tuple(sorted(p['sha256'] for p in parts))
    a,b = stamp(cpu),stamp(a100)
    if not a[0] or not a[1] or len(a[2])!=4 or a!=b:
        raise ValueError('registry CPU and A100 inputs, protocol or executable differ; publish separately')


def main():
    p = argparse.ArgumentParser(description='Render local aggregate-only v6 publication artifacts')
    p.add_argument('--cpu',type=Path,default=HERE/'results_cpu_v6.json')
    p.add_argument('--registry-cpu',type=Path)
    p.add_argument('--a100',type=Path,default=HERE/'results_a100_v6.json')
    p.add_argument('--out-dir',type=Path,default=HERE)
    args = p.parse_args()
    cpu,a100 = read_stage(args.cpu,'cpu'),read_stage(args.a100,'a100')
    registry = read_stage(args.registry_cpu,'cpu') if args.registry_cpu is not None else cpu
    check_registry_provenance(registry,a100)
    stages = [('Registry CPU',registry),('A100 registry',a100)]
    md,tex = tables(cpu,a100)
    reg_md,reg_tex = registry_tables(stages)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    (args.out_dir/'V6_METRICS.md').write_text(md+reg_md,encoding='utf-8')
    (args.out_dir/'V6_METRICS.tex').write_text(tex,encoding='utf-8')
    (args.out_dir/'V6_REGISTRY_METRICS.tex').write_text(reg_tex,encoding='utf-8')
    figures = plot_public(cpu,args.out_dir)
    registry_figures = plot_registry(stages,args.out_dir)
    print(json.dumps({'cpu_status':cpu['status'],'registry_status':registry['status'],'a100_status':a100['status'],
                      'public_figures_written':figures,'registry_figures_written':registry_figures}))


if __name__=='__main__':
    main()
