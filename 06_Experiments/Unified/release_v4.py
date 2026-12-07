"""Inventory original+new artifacts; publish exhaustive aggregate tables without printing blobs."""
import argparse,gc,hashlib,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from reproduce import ROOT,EXPERIMENTS,V2,V3,V4,bundles,digest_paths
from manuscript import artifact,Number


def manifest(paths):
    return ''.join(p.relative_to(ROOT).as_posix()+':'+hashlib.sha256(p.read_bytes()).hexdigest()+'\n' for p in sorted(paths)).encode()


def table_lines(o,path=()):
    def safe(s):return str(s).replace('|','\\|').replace('\n',' ')
    if isinstance(o,dict):
        for k,z in o.items():yield from table_lines(z,(*path,k))
    elif isinstance(o,list) and any(isinstance(v,(list,dict)) for v in o):
        for j,v in enumerate(o):yield from table_lines(v,(*path,str(j)))
    else:
        val=', '.join('not estimable' if v is None else safe(v) for v in o) if isinstance(o,list) else 'not estimable' if o is None else safe(o)
        yield '| `'+safe(' / '.join(path))+'` | '+val+' |'


def produce(mode):
    base=bundles(EXPERIMENTS)+[ROOT/'07_Results/Figures'/('Unified_forecast_contrasts.'+x) for x in ('svg','png')];prior=base+bundles(V2)+bundles(V3);assert len(prior)==56 and digest_paths(prior)=='3f65addcd84437541bf169e62898373d81e7065ad600d6e24307604b1aa4178b';paths=prior+bundles(V4);content=manifest(paths);lines=['# V4 complete aggregate tables','','All published result fields, including uncertainty limits, denominators, fold diagnostics, unsupported cells, comparisons and source hashes. No individual records or predictions. Array indices under `folds` identify fits, not people. Manuscript tables give the clinical units and definitions.',''];count=0
    for name in V4:
        lines+=['## '+name,'','[Aggregate source](results/'+name+'.json).','','| Quantity (path in aggregate) | Value |','|---|---|'];rows=list(table_lines(artifact(name)));count+=len(rows);lines+=rows+[''];del rows;gc.collect()
    for file,data in [(HERE/'V4_ARTIFACTS.sha256',content),(HERE/'V4_TABLES.md',('\n'.join(lines)+'\n').encode())]:
        if mode=='save' and not file.exists():
            with file.open('xb') as w:w.write(data)
        if file.read_bytes()!=data:raise ValueError('release inventory/table mismatch; not overwriting '+file.name)
    print('Inventory only; not a recomputation. Aggregate table rows:',count,'; prior:',digest_paths(prior),'; v4:',digest_paths(bundles(V4)),'; all',len(paths),hashlib.sha256(content).hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['save','check']);produce(p.parse_args().mode)
