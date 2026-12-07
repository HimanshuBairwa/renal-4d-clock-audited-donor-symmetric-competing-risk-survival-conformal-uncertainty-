"""Static, monochrome companion plots for additive experiments. Tables contain exact numbers."""
import matplotlib.pyplot as plt


def forest(ax, rows, xlabel):
    ax.axvline(0, ls=':', lw=1, color='.45')
    for y, (_, value, ci) in enumerate(rows):
        ax.hlines(y, ci[0], ci[1], lw=1.8, color='.25')
        ax.plot(value, y, 'o', ms=6, color='.15')
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlabel(xlabel); ax.spines[['right','top','left']].set_visible(False)
    ax.grid(axis='x', alpha=.15)


def draw(name, r):
    if name == 'molecular_v2':
        fig, axes = plt.subplots(1,2,figsize=(10,4),sharex=True)
        for ax, (clock,q) in zip(axes,r['clocks'].items()):
            rows=[]
            for key, label in [('5D_1W->6D_1W','Day 5 to 6'),('6D_1W->2W_3M','Day 6 to week 2'),('2W_3M->5W_3M','Week 2 to 5'),('adjacent','Adjacent'),('all_ordered','All ordered')]:
                z=q['benchmarks'][key]['metrics']['FR_OU_dual_regime']['TV']
                rows.append((label,z['delta_vs_LOCF'],z['paired_delta_ci95']))
            forest(ax,rows,'TV difference vs persistence'); ax.set_title(clock.replace('_',' '))
        fig.suptitle('Urine composition forecasts: paired recipient differences (95% intervals)')
    elif name == 'zenodo_microbiome':
        fig,axes=plt.subplots(1,2,figsize=(9,3.5),sharex=True)
        for ax,(site,q) in zip(axes,r['sites'].items()):
            rows=[]
            for key in ['adjacent','all_ordered']:
                z=q['benchmarks'][key]['metrics']['FR_OU_dual_regime']['TV']
                rows.append((key.replace('_',' '),z['delta_vs_LOCF'],z['paired_delta_ci95']))
            forest(ax,rows,'TV difference vs persistence'); ax.set_title(site)
        fig.suptitle('Renal-transplant microbiome: held-out composition forecasts (95% intervals)')
    elif name == 'geo_v2':
        fig,axes=plt.subplots(1,2,figsize=(9,3.8),sharex=True)
        for ax,(acc,q) in zip(axes,r['accessions'].items()):
            labels=['Signed sum','Signed: permuted','Magnitude','Magnitude: permuted']
            vals=[q['group_stability'][mode][k]['tau'] for mode in ['abs_signed_sum','total_magnitude'] for k in ['observed','permuted']]
            ax.scatter(vals,range(4),c='.2'); ax.set_yticks(range(4),labels); ax.invert_yaxis()
            ax.set_xlim(-1.05,1.05); ax.axvline(0,ls=':',c='.5'); ax.set_title(acc); ax.set_xlabel('Mean pairwise Kendall tau-b')
            ax.spines[['right','top','left']].set_visible(False)
        fig.suptitle('Attribution rank stability: named groups vs size-matched permutations')
    elif name == 'thoracic_tx90':
        fig,ax=plt.subplots(figsize=(8,2.9)); ax.axis('off')
        ax.text(.03,.83,'Thoracic graft failure: transplant + 90 days',fontsize=15,weight='bold')
        ax.text(.03,.54,'Index transplant date not available in the supplied episode tables.',fontsize=12)
        ax.text(.03,.29,'Failure count, same-day tie rate and incremental HLA Brier score: not estimable.',fontsize=10.5)
        ax.text(.03,.08,'This is an input audit, not a zero-event cohort.',fontsize=10,color='.25')
    else:
        raise ValueError(name)
    return fig
