"""Deterministic small multiples: marker = estimate; whisker = actual 95% interval."""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

INK='#1559a1'


def intervals(ax,rows,xlabel):
    for i,(label,datum) in enumerate(rows):
        val=datum.get('estimate',datum.get('mean'));ci=datum['ci95'];
        if val is not None:ax.scatter(val,i,s=37,facecolor=INK,edgecolor='white',linewidth=.7,zorder=4)
        if ci is not None:ax.hlines(i,ci[0],ci[1],color=INK,lw=1.45);ax.plot(ci,[i,i],linestyle='none',marker='|',color=INK,ms=6)
    ax.set_yticks(range(len(rows)),[k for k,v in rows],fontsize=8.5);ax.set_ylim(len(rows)-.4,-.6);ax.set_xlabel(xlabel,fontsize=9);ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color('#9ca9b7');ax.tick_params(axis='y',length=0);ax.grid(axis='x',color='#dfe5eb',lw=.7);ax.set_axisbelow(True)


def draw(name,r):
    mpl.rcParams['savefig.dpi']=240;fig,axes=plt.subplots(2,2,figsize=(11,6.9));axes=axes.ravel();panels=[]
    if name=='renal_esrd_v4':
        risk=r['risk']['horizons']['1825']['models'];panels.append(('Discrimination at five years',[(k,risk[k]['auc']) for k in risk],'IPCW AUROC',None));
        for key,desc in [('EF_only->FEV_only','EF-only to FEV-only'),('FEV_only->EF_only','FEV-only to EF-only')]:
            m=r['transport'][key]['models'];panels.append((desc,[(k,m[k]['drift']) for k in ['zero_shot','temperature','Platt','target_native']],'Predicted minus observed 5-year fraction',0))
        m=r['creatinine']['730']['methods'];panels.append(('Creatinine at 730 days',[(k,m[k]['width']) for k in m],'Patient-mean interval width (mg/dL)',None));title='Recorded renal events and creatinine after thoracic transplantation'
    elif name=='simplex_duality_v4':
        C=r['cohorts'];
        for block,title_ in [('all_ordered','All forward pairs'),('adjacent','Adjacent visits')]:panels.append((title_,[(k,v['blocks'][block]['methods']['selected']['TV']['minus_Power_TV']) for k,v in C.items()],'Paired TV difference vs v3 (lower is better)',0))
        panels.append(('Day 5 to day 6',[(k,C[k]['blocks']['D5_to_D6']['methods']['selected']['TV']['minus_LOCF']) for k in ['phase_offset','week_index']],'Paired TV difference vs persistence',0));panels.append(('Local uncertainty regions',[(k,v['regions']['TV']['local_minus_constant_radius']) for k,v in C.items()],'Paired change in TV radius',0));title='Simplex geometry across assay regimes'
    elif name=='rashomon_spectral_v4':
        m=r['performance']['models'];dd=r['performance']['paired_difference'];
        for k,lab in [('auc','Diagnostic discrimination'),('brier','Calibration-sensitive error')]:panels.append((lab,[(n.replace('_',' '),m[n][k]) for n in m if not n.endswith('selected')],{'auc':'OOF AUROC','brier':'OOF Brier score'}[k],None))
        for k,lab in [('auc','Incremental discrimination'),('ece','Incremental calibration error')]:panels.append((lab,[(n.replace('_',' '),dd[n][k]) for n in dd if n.startswith('full')],'Paired difference vs selected nine-feature model',0));title='Recipient-disjoint diagnostic performance, GSE230858'
    elif name=='conformal_survival_v4':
        for nm,d in r['cohorts'].items():
            b=d['bounds'];methods=['conservative','estimated_IPCW','safeguarded'];rows=[(typ+' / '+k.replace('estimated_IPCW','IPCW'),b[typ]['90'][k]) for typ in ['raw','coupled'] for k in methods];panels.append((nm+' · lower time',[(s,z['mean_lower_time']) for s,z in rows],'Mean lower bound ('+d['time_unit']+')',None));panels.append((nm+' · coverage',[(s,z['IPCW_coverage_supported']) for s,z in rows],'Censor-adjusted coverage (nominal 0.90)',.9));
        title='What lower survival time can the recorded follow-up support?'
    else:raise ValueError(name)
    for i,(panel,ax) in enumerate(zip(panels,axes)):
        title_,rows,lab,ref=panel;intervals(ax,rows,lab);ax.set_title(chr(65+i)+'   '+title_,loc='left',fontsize=11,fontweight='bold',pad=10)
        if ref is not None:ax.axvline(ref,ls='--',lw=1,color='#727f8d')
    fig.suptitle(title,fontsize=14,fontweight='bold');return fig
