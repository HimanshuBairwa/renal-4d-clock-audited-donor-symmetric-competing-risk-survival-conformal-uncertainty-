"""Summary figure generated entirely from the saved aggregate JSON; no clinical data input."""
from pathlib import Path
import argparse,io,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'05_Implementation'))
from experiment_io import persist
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main(mode):
    folder=ROOT/'06_Experiments/Unified/results';read=lambda n:json.loads((folder/(n+'.json')).read_text(encoding='utf-8'))['results'];a,b=read('molecular'),read('thoracic');mpl.rcParams.update({'svg.hashsalt':'btp-contrast-v1','font.family':'DejaVu Sans','svg.fonttype':'none','figure.dpi':120});fig,axes=plt.subplots(1,2,figsize=(12,4.8));m=a['benchmarks'];left=[]
    for label,key,method in [('Day 5 → day 6','5D_1W->6D_1W','FR_OU'),('Day 6 → week 2 (3M)','6D_1W->2W_3M','FR_OU'),('Week 2 → week 5 (3M)','2W_3M->5W_3M','FR_OU'),('All ordered pairs','all_ordered','FR_OU'),('Hidden day 5*','day5_retrospective','FR_midpoint')]:
        z=m[key]['metrics'][method]['TV'];left.append((label+'  n='+str(m[key]['persons']),z['delta_vs_LOCF'],*z['paired_delta_ci95']))
    right=[]
    for label,kind,key in [('Fixed 1 year','forecast','365'),('Fixed 2 years','forecast','730'),('Observed test date','observed_gap_forecast','all')]:
        z=b[kind]['results'][key]['methods'];k=z['continuous_time_residual_HGB'];right.append((label,k['person_macro_mae']-z['locf']['person_macro_mae'],*k['paired_MAE_delta_CI_1000']))
    for ax,records,title,xlabel in zip(axes,[left,right],['Urine spectral profiles','Thoracic creatinine'],['Fisher–Rao minus persistence: TV error','Residual boosting minus persistence: MAE']):
        for i,(_,delta,lo,hi) in enumerate(records):
            ax.plot([lo,hi],[i,i],color='#354956',linewidth=2);ax.plot(delta,i,marker='D' if '*' in records[i][0] else 'o',color='#152935',markersize=6)
        ax.axvline(0,color='gray',linestyle='--',linewidth=1);ax.set_yticks(range(len(records)),[r[0] for r in records]);ax.invert_yaxis();ax.set_xlabel(xlabel,fontsize=9);ax.set_title(title,loc='left',fontweight='bold');ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='x',alpha=.14);ax.margins(x=.12,y=.15)
    fig.suptitle('Accuracy gains depend on the prediction task and horizon',fontsize=15,fontweight='bold');fig.text(.03,.047,'Left of zero: less error. Whiskers are conditional, paired person-bootstrap intervals; the panels have different units.',fontsize=9);fig.text(.03,.012,'*Hidden day 5 uses day 6: retrospective reconstruction, not a forecast. Data: Yozgat et al. (CC BY 4.0) and thoracic STAR stress test.',fontsize=8);fig.tight_layout(rect=[0,.095,1,.94]);files={}
    for fmt,meta in [('svg',{'Date':None,'Creator':'BTP reproducible benchmark'}),('png',{'Software':'BTP reproducible benchmark'})]:
        buf=io.BytesIO();fig.savefig(buf,format=fmt,dpi=120,metadata=meta,facecolor='white');files['07_Results/Figures/Unified_forecast_contrasts.'+fmt]=buf.getvalue()
    plt.close(fig);return persist(files,mode)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['save','check']);print(json.dumps(main(p.parse_args().mode),sort_keys=True))
