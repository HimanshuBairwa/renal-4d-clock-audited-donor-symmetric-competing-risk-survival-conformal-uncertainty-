import argparse
import gc
from hashlib import sha256
import importlib.metadata as versions
import json
import os
from pathlib import Path
import platform
import sys
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
IMPL = ROOT/'05_Implementation'
sys.path.insert(0,str(IMPL))

from v6_pan_optn.archives import StarExport, auxiliary_audit, private_dir, sha256 as file_sha256
from v6_pan_optn.release import atomic_json, validate_result


FROZEN = '5deecf2d9eadef54b26bdf80fd61f0c528e5ad8dbb9b010e7efbd14524e29412'
REGISTRY = ('kidney','living','thoracic90','thoracic365','liver','recovery','thoracic_cni','thoracic_transfer')


def verify_frozen():
    index = HERE.parent/'V4_ARTIFACTS.sha256'
    if file_sha256(index)!=FROZEN:
        raise ValueError('frozen v4 manifest digest changed')
    lines = index.read_text(encoding='utf-8').splitlines()
    if len(lines)!=68:
        raise ValueError('frozen v4 manifest length changed')
    for line in lines:
        path,digest = line.rsplit(':',1)
        if file_sha256(ROOT/path)!=digest:
            raise ValueError(f'frozen v4 artifact changed: {path}')
    return {'v4_files_verified':len(lines),'v4_manifest_sha256':FROZEN}


def fingerprint():
    paths = sorted((IMPL/'v6_pan_optn').glob('*.py'))+[Path(__file__),HERE/'protocol.json']
    return sha256(''.join(file_sha256(p) for p in paths).encode()).hexdigest()


def environment():
    out = {'python':platform.python_version(),'os':platform.system()}
    for package in ('numpy','scipy','pandas','scikit-learn','torch'):
        try:
            out[package] = versions.version(package)
        except versions.PackageNotFoundError:
            out[package] = None
    return out


def smoke(require_torch):
    import importlib.util
    import numpy as np
    from v6_pan_optn.contracts import components
    from v6_pan_optn.geometry import power_path
    from v6_pan_optn.maths import trajectory
    check = verify_frozen()
    f = components([1,2,2,3],[10,10,20,20])
    if len(np.unique(f))!=1 or not np.isclose(power_path([0,1],[1,0],.8,.25).sum(),1.):
        raise AssertionError('component or composition smoke failed')
    s, c = trajectory(np.array([[[0.,.02],[.02,.01]]]),[0,90,365],[90,365])
    if not np.allclose(s+c.sum(-1),1.):
        raise AssertionError('competing risk probability mass not conserved')
    torch_check = None
    if require_torch or importlib.util.find_spec('torch') is not None:
        from v6_pan_optn.torch_engine import parity
        torch_check = parity('cpu')
    return {'status':'passed','numpy_smoke':'passed','legacy':check,'torch':torch_check}


def cuda_preflight(args):
    if args.device!='cuda' or not args.bf16 or args.seeds!=5:
        raise ValueError('train_a100 requires --device cuda --bf16 --seeds 5')
    import torch
    from v6_pan_optn.torch_engine import parity
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no A100 run was started')
    device = torch.device('cuda',torch.cuda.current_device())
    prop = torch.cuda.get_device_properties(device)
    if 'A100' not in prop.name or prop.total_memory < 75*(1<<30) or not torch.cuda.is_bf16_supported():
        raise RuntimeError('an A100 80GB device with bfloat16 support is required')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    proof = parity(device)
    a = torch.ones((16,16),device=device)
    with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
        b = a @ a
    if b.dtype!=torch.bfloat16 or not bool(torch.all(b==16)):
        raise AssertionError('CUDA BF16 matmul preflight failed')
    return device,{'gpu_name':prop.name,'gpu_memory_bytes':prop.total_memory,'cuda_runtime':torch.version.cuda,
                  'bf16_preflight':True,'torch_parity':proof}


def _parse():
    p = argparse.ArgumentParser(description='Pan-OPTN v6 research benchmark; outputs aggregates only')
    p.add_argument('--mode',required=True,choices=('audit','smoke','build_cache','pilot','train_a100'))
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--bf16',action='store_true')
    p.add_argument('--seeds',type=int,default=1)
    p.add_argument('--require-torch',action='store_true')
    p.add_argument('--star-archives',type=Path,nargs=4)
    p.add_argument('--audit-zip',type=Path)
    p.add_argument('--work-dir',type=Path)
    p.add_argument('--uci-archive',type=Path)
    p.add_argument('--results',type=Path)
    p.add_argument('--cohort',nargs='+')
    p.add_argument('--public-only',action='store_true')
    p.add_argument('--no-public',action='store_true')
    p.add_argument('--resume-results',action='store_true')
    return p.parse_args()


def main():
    for v in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ.setdefault(v,'1')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    args = _parse()
    if args.mode!='train_a100' and (args.device!='cpu' or args.bf16 or args.seeds!=1):
        raise ValueError('CUDA, BF16, and multiple seeds are reserved for train_a100')
    if args.public_only and (args.mode!='pilot' or args.no_public):
        raise ValueError('--public-only is for CPU pilot mode')
    if args.mode=='smoke':
        print(json.dumps(smoke(args.require_torch),sort_keys=True))
        return 0
    if args.mode=='audit':
        if not args.star_archives or not args.audit_zip:
            raise ValueError('audit requires the four archive paths and the auxiliary package')
        with StarExport(args.star_archives) as export:
            result = {'archives':export.inventory(recount=True),'auxiliary':auxiliary_audit(args.audit_zip)}
        if args.results:
            atomic_json(args.results,result)
        print(json.dumps({k:result['archives'][k] for k in ('files','bom_files','manifest_rows','actual_rows')}))
        return 0
    config = json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    stage = 'a100' if args.mode=='train_a100' else 'cpu'
    device, env = cuda_preflight(args) if stage=='a100' else (None,{})
    code = fingerprint()
    checked = verify_frozen()
    cache = work = folder = None
    if not args.public_only:
        if not args.star_archives or not args.audit_zip or not args.work_dir:
            raise ValueError('registry work requires four archive paths, audit ZIP and a private work directory')
        from v6_pan_optn.cache import build_cache
        work = private_dir(args.work_dir,ROOT)
        folder = work/'star'
        cache = build_cache(args.star_archives,args.audit_zip,folder,config)
        if args.mode=='build_cache':
            print(json.dumps({k:v['n'] for k,v in cache['studies'].items()},sort_keys=True))
            return 0
    from v6_pan_optn.public import PUBLIC, run_public
    allowed = ([] if args.public_only else list(REGISTRY)) + ([] if args.no_public else list(PUBLIC))
    names = list(dict.fromkeys(args.cohort or allowed))
    if not set(names)<=set(allowed):
        raise ValueError('requested cohort is outside the selected mode')
    out_path = args.results or HERE/f'results_{stage}_v6.json'
    result = {'schema':'pan-optn-v6','stage':stage,'status':'partial','cohorts':{},'environment':dict(environment(),**env),
              'configuration':{'protocol_sha256':file_sha256(HERE/'protocol.json'),'code_sha256':code,
                               'seeds':[config['seed'] + i for i in range(args.seeds)]},
              'verification':dict(checked,registry='cache prepared' if cache else 'not run')}
    if cache:
        result['audit'] = cache['audit']
    if args.resume_results and out_path.exists():
        prior = validate_result(json.loads(out_path.read_text(encoding='utf-8')))
        if prior['stage']!=stage or prior['status']=='pending' or prior['configuration']!=result['configuration'] or prior.get('audit')!=result.get('audit'):
            raise ValueError('previous results do not match this executable, setting or archive provenance')
        result['cohorts'] = prior['cohorts']
    for name in names:
        if name in PUBLIC:
            if name=='UCI_CKD' and not args.uci_archive:
                record = {'status':'blocked','reason':'--uci-archive was not supplied'}
            else:
                try:
                    record = run_public(name,config,args.uci_archive)
                except (URLError,TimeoutError,ConnectionError) as exc:
                    record = {'status':'blocked','reason':f'public source unavailable ({type(exc).__name__})'}
        else:
            record = fit_registry(name,stage,folder,work,cache,config,result,device,args.bf16)
        result['cohorts'][name] = record
        atomic_json(out_path,validate_result(result))
        print(f"v6 {name}: {record['status']}",flush=True)
        gc.collect()
    if cache and set(REGISTRY)<=set(result['cohorts']) and all(result['cohorts'][n]['status']=='measured' for n in REGISTRY[:6]):
        result['status']='completed'
    atomic_json(out_path,validate_result(result))
    return 0


def fit_registry(name,stage,folder,work,cache,config,result,device,bf16):
    from v6_pan_optn.cache import load_study
    from v6_pan_optn.experiments import cni_association,evaluate,recovery_model,thoracic_transfer
    mode = 'full' if stage=='a100' else 'pilot'
    if name=='recovery':
        key = 'recovery_'+mode
        sample = load_study(folder,key,cache['studies'][key])
        return dict(cache['recovery'],propensity=recovery_model(sample,config))
    if name=='thoracic_cni':
        if name not in cache['studies']:
            return {'status':'blocked','reason':'no admissible consecutive CNI follow-up intervals'}
        return cni_association(load_study(folder,name,cache['studies'][name]),config)
    key = ('thoracic365' if name=='thoracic_transfer' else name)+'_'+mode
    m = cache['studies'][key]
    study = load_study(folder,key,m)
    if name=='thoracic_transfer':
        return thoracic_transfer(study,config)
    group = 'kidney' if name=='living' else 'thoracic' if name.startswith('thoracic') else name
    knots = config[group+'_knots']
    sequence = group=='thoracic'
    if stage=='cpu':
        return evaluate(study,config,knots,[365,1825],require_history=sequence)
    ckpt = work/'checkpoints'/name
    ckpt.mkdir(parents=True,exist_ok=True)
    provenance = [cache['definition'],m['file_hashes'],result['configuration'],device.type,bf16,config['torch']]
    return evaluate(study,config,knots,[365,1825],gpu=(ckpt,provenance,device,bf16,result['configuration']['seeds'],
                                                      m['donor_columns'],config['cause_heads'][group]),
                    require_history=sequence)


if __name__=='__main__':
    sys.exit(main())
