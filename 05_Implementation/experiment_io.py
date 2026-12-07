"""Deterministic aggregate-only experiment artifacts. No overwrites of differing prior runs."""
import io,json,hashlib,platform
from importlib import metadata
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,(np.bool_,bool)):return bool(x)
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,(np.floating,float)):
        if not np.isfinite(x):raise ValueError('Unreported nonfinite metric')
        return float(format(x,'.10g'))
    return x


def make_outputs(name,result,plot):
    import matplotlib as mpl
    mpl.use('Agg');import matplotlib.pyplot as plt
    mpl.rcParams.update({'svg.hashsalt':'btp-unified-v1','font.family':'DejaVu Sans','svg.fonttype':'none','figure.dpi':120,'savefig.dpi':120})
    env={n:metadata.version(n) for n in ['numpy','scipy','scikit-learn','pandas','matplotlib','shap','pytest','threadpoolctl','defusedxml']};env['python']=platform.python_version()
    result=clean({'experiment':name,'environment':env,'results':result});files={f'06_Experiments/Unified/results/{name}.json':(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()}
    fig=plot(result['results']);fig.tight_layout()
    for fmt in ['svg','png']:
        buf=io.BytesIO();meta={'Date':None,'Creator':'BTP reproducible benchmark'} if fmt=='svg' else {'Software':'BTP reproducible benchmark'};fig.savefig(buf,format=fmt,metadata=meta,facecolor='white');files[f'07_Results/Figures/Unified_{name}.{fmt}']=buf.getvalue()
    plt.close(fig);return files


def persist(files,mode):
    stats={}
    for rel,data in files.items():
        path=ROOT/rel
        if mode=='save' and not path.exists():
            path.parent.mkdir(exist_ok=True,parents=True)
            with path.open('xb') as s:s.write(data)
        if mode in ('check','save') and (not path.is_file() or path.read_bytes()!=data):raise ValueError(f'missing or different artifact: {rel}; not overwriting')
        stats[rel]=hashlib.sha256(data).hexdigest()
    return stats
