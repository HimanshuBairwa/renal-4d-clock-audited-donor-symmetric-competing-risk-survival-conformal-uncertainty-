"""Execute with -I -B. save=non-overwriting; check=recompute and compare every artifact byte."""
import argparse,os,sys,json
from pathlib import Path
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'05_Implementation'))
from experiment_io import make_outputs,persist
from threadpoolctl import threadpool_limits

EXTENSIONS = ('molecular_v2', 'zenodo_microbiome', 'geo_v2', 'thoracic_tx90')


V3=('unified_semigroup_v3','geo_coalition_v3','uae_monotone_v2','thoracic_conformal_manski')


V4=('renal_esrd_v4','simplex_duality_v4','rashomon_spectral_v4','conformal_survival_v4')

def plot(name,r):
    if name in V4:
        from figures_v4 import draw
        return draw(name,r)
    if name in V3:
        from v3_plots import draw
        return draw(name,r)
    if name in EXTENSIONS:
        # -I excludes the script directory: add only this trusted project directory.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from extension_plots import draw
        return draw(name, r)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.4));labels=[];vals=[]
    if name=='thoracic':
        labels=list(r['cif']);vals=[r['cif'][k]['platt']['brier_ipcw'] for k in labels];ax.set_title('Thoracic landmark: held-out one-year graft-failure CIF');axis='IPCW Brier score (lower is better)';labels=['Clock','Physiology','Clock + physiology','Joint + initial HLA*'];fig.text(.98,.01,'* HLA availability timing unverified; sensitivity only.',ha='right',fontsize=8)
    elif name=='thoracic_sensitivity':
        tab=r['heldout_probability_bins'];xx=[v['mean_prediction'] for v in tab];yy=[v['primary_observed'] for v in tab];zz=[v['failure_first_observed'] for v in tab];hi=max(xx+yy+zz);ax.plot([0,hi],[0,hi],':',color='gray',label='Identity');ax.plot(xx,yy,'o-',label='Death first (primary)');ax.plot(xx,zz,'s--',label='Failure first (sensitivity)');ax.set_xlabel('Held-out mean primary predicted probability');ax.set_ylabel('IPCW observed fraction');ax.set_title('Thoracic CIF: same-day event order changes the calibration target');ax.legend();return fig
    elif name=='polytope':
        labels=list(r['assays']);vals=[r['assays'][k]['expected_width_drop'] for k in labels];ax.set_title('Idealized assay designs: reduction in C − L ambiguity');axis='Expected reduction in feasible contrast width';labels=['Classical-sensitive','Lectin-sensitive','Alternative-sensitive','10% cross-response','Duplicate shared C3']
    elif name in ('molecular','molecular_weeks'):
        tab=r['benchmarks']['all_ordered']['metrics'];labels=list(tab);vals=[tab[k]['TV']['mean'] for k in labels];ax.set_title('Yozgat urine profiles: nested held-out-person forecasting');axis='Participant-mean total variation (lower is better)'
    elif name=='uae':
        labels=[];vals=[]
        for h,z in r['horizons'].items():
            for m,v in z['models'].items():labels.append(f'{h} mo: {m}');vals.append(v['brier_ipcw'])
        ax.set_title('Al-Shamsi native CKD: censor-aware horizon prediction');axis='Out-of-fold IPCW Brier score'
    elif name.startswith('geo'):
        labels=['Features','Groups','Random size-matched groups'];vals=[r['stability'][k]['tau'] for k in ['features','groups','random_groups']];ax.set_title(r['accession']+': held-out attribution rank stability');axis='Mean pairwise Kendall tau-b'
    elif name=='zenodo_views':
        labels=r['serum_assays'];vals=[max((z['matched_header_sample_IDs'] for z in r['audited_members'][k]['sheet_schema'].values()),default=0) for k in labels];labels=['NEG ion mode','POS ion mode'];ax.set_title('Serum metadata: exact sample identifiers recovered in matrix headers');axis='Matched identifiers (not longitudinal recipients)'
    elif name=='zenodo':
        labels=['ZIP members','Assay workbooks','Metadata workbooks'];vals=[r['zip_entries'],len(r['serum_assays']),len(r['metadata_workbooks'])];ax.set_title('Zenodo: directly inspected archive schema');axis='Count (not patients)'
    else:raise ValueError(name)
    ax.barh(range(len(vals)),vals,color='#41596c');ax.set_yticks(range(len(vals)),labels);ax.invert_yaxis();ax.set_xlabel(axis);ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.17);return fig


def main():
    p=argparse.ArgumentParser();p.add_argument('--v4',action='store_true',help='require an additive v4 experiment');p.add_argument('experiment',choices=['thoracic','thoracic_sensitivity','polytope','molecular','molecular_weeks','uae','geo230858','geo142667','zenodo','zenodo_views',*EXTENSIONS,*V3,*V4]);p.add_argument('mode',nargs='?',choices=['save','check','summary']);a=p.parse_args()
    if a.v4 and a.experiment not in V4:p.error('--v4 needs a v4 experiment')
    if a.mode is None:
        if a.experiment not in V4:p.error('mode required for legacy experiments')
        a.mode='save'
    with threadpool_limits(limits=1):
        if a.experiment in V4:
            from importlib import import_module
            r=import_module(a.experiment).run()
        elif a.experiment=='thoracic':from clinical_benchmark import run;r=run()
        elif a.experiment=='polytope':from polytope_xai import design_experiment;r=design_experiment()
        elif a.experiment in ('molecular','molecular_weeks'):from riemannian_ou import benchmark;r=benchmark('week_index' if a.experiment=='molecular_weeks' else 'phase_offset')
        elif a.experiment=='thoracic_sensitivity':from thoracic_sensitivity import run;r=run()
        elif a.experiment=='molecular_v2':from riemannian_ou import benchmark_v2;r=benchmark_v2()
        elif a.experiment=='zenodo_microbiome':from public_sources import zenodo_microbiome;r=zenodo_microbiome()
        elif a.experiment=='geo_v2':from public_benchmarks import geo_v2;r=geo_v2()
        elif a.experiment=='thoracic_tx90':from thoracic_sensitivity import tx90;r=tx90()
        elif a.experiment=='unified_semigroup_v3':from semigroup_v3 import run;r=run()
        elif a.experiment=='geo_coalition_v3':from coalition_v3 import run;r=run()
        elif a.experiment=='uae_monotone_v2':from survival_v3 import run;r=run()
        elif a.experiment=='thoracic_conformal_manski':from clinical_v3 import run;r=run()
        else:from public_benchmarks import run;r=run(a.experiment)
        files=make_outputs(a.experiment,r,lambda x:plot(a.experiment,x));print(json.dumps({'experiment':a.experiment,'mode':a.mode,'digests':persist(files,a.mode)},sort_keys=True),flush=True)
if __name__=='__main__':main()
