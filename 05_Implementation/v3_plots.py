"""Publication panels from aggregate JSON only; all values stay on their original scale."""
import matplotlib.pyplot as plt


def draw(name,r):
    # make_outputs sets the frozen v1/v2 defaults before calling us; only new panels use this DPI.
    plt.rcParams['savefig.dpi']=240
    if name=='unified_semigroup_v3':
        fig,ax=plt.subplots(figsize=(8,4));rows=[]
        for k,v in r['cohorts'].items():
            b=v['benchmarks']['all_ordered']['methods']['Power_TV']['TV']['minus_v2'];rows.append((k,b))
        for i,(k,b) in enumerate(rows):ax.hlines(i,*b['ci95'],color='.25',lw=2);ax.plot(b['mean'],i,'o',color='.15')
        ax.axvline(0,ls=':',c='.5');ax.set_yticks(range(len(rows)),[k for k,_ in rows]);ax.invert_yaxis();ax.set_xlabel('All-ordered TV difference from v2 (paired recipient 95% intervals)');ax.set_title('Smooth clock and training-selected power path')
    elif name=='geo_coalition_v3':
        fig,axes=plt.subplots(1,2,figsize=(9,4),sharex=True)
        for ax,(acc,d) in zip(axes,r['series'].items()):
            for j,k in enumerate(('signed','magnitude','coalition')):
                s=d['games'][k];ax.plot(s['observed']['tau'],j,'o',color='.1',label='Named' if j==0 else None);ax.plot(s['permutation_mean_tau'],j,'x',color='.4',label='Permuted' if j==0 else None)
            ax.set_yticks([0,1,2],['Signed sum','Magnitude','Atomic game']);ax.set_xlim(-1.05,1.05);ax.axvline(0,ls=':',c='.6');ax.legend();ax.set_title(acc);ax.set_xlabel('Mean rank tau-b')
    elif name=='uae_monotone_v2':
        fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True)
        for ax,(k,d) in zip(axes,r['models'].items()):
            for n,style in [('raw','o:'),('cummax','x--'),('coupled','s-')]:
                ax.plot([24,48,60],[d['horizons'][str(h)][n]['brier_ipcw'] for h in [24,48,60]],style,label=n,c={'raw':'.6','cummax':'.35','coupled':'.1'}[n]);
            ax.set_title(k);ax.set_xlabel('Horizon (months)');ax.legend()
        axes[0].set_ylabel('Held-out IPCW Brier score')
    elif name=='thoracic_conformal_manski':
        fig,ax=plt.subplots(figsize=(8,4));rows=list(r['identification']['budgets'].items());
        for i,(k,d) in enumerate(rows):ax.hlines(i,d['lower'],d['upper'],lw=4,colors='.25');ax.plot([d['lower'],d['upper']],[i,i],'|',c='.1')
        ax.axvline(r['identification']['ipcw_test_estimate'],ls=':',c='.4',label='Death-first IPCW');ax.legend();ax.set_yticks(range(len(rows)),['Budget '+k for k,_ in rows]);ax.set_xlabel('Held-out mean failure fraction / completion probability');ax.set_title('Thoracic registry: outcome ambiguity is not model uncertainty')
    else:raise ValueError(name)
    return fig
