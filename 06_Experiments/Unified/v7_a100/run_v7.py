import argparse
import gc
import json
import os
from pathlib import Path
import re
import sys
from tempfile import gettempdir, mkdtemp
from time import perf_counter
from urllib.error import URLError

for _key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_key,'1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'05_Implementation'))

from v6_pan_optn.archives import private_dir, sha256
from v6_pan_optn.release import atomic_json
from v7_sota.release import (HERE, ROOT, SCHEMA, RssGuard, _peak_rss_bytes, configurations, environment, fingerprint,
                            numerical_pools_are_single, protocol_config, public_study, renal_public_gates,
                            renal_registry_gates, require_host_ram, v8_1_bundle_fingerprint, validate_receipt,
                            verify_frozen)
from v8_renal.lanes import (APPENDIX, BLOCKED_PUBLIC, KIDNEY_PUBLIC, RENAL_TRAIN, RENAL_EVAL, approved_private_root,
                            unsynced_path)


def parse(argv):
    p = argparse.ArgumentParser(description='Renal-4D: retrospective kidney-only evidence, aggregate receipts')
    p.add_argument('--mode',required=True,choices=('pilot','train_a100','audit','smoke'))
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--bf16',action='store_true')
    p.add_argument('--seeds',type=int,default=1)
    p.add_argument('--work-dir',type=Path)
    p.add_argument('--v6-cache',type=Path)
    p.add_argument('--clock-contract',type=Path)
    p.add_argument('--clock-sensitivity',action='store_true',help='private recorded-date sensitivity; never the strict primary fit')
    p.add_argument('--star-archives',type=Path,nargs=4)
    p.add_argument('--audit-zip',type=Path)
    p.add_argument('--uci-archive',type=Path)
    p.add_argument('--results',type=Path)
    p.add_argument('--cohort',nargs='+')
    p.add_argument('--protocol',default='v8',choices=('v8','v8.1'),
                   help='retrospective protocol selector; v8 is byte-identical to the locked legacy run')
    p.add_argument('--torch-budget',type=int)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--public-only',action='store_true')
    g.add_argument('--no-public',action='store_true')
    lane = p.add_mutually_exclusive_group()
    lane.add_argument('--renal-only','--kidney-only',action='store_true')
    lane.add_argument('--legacy-appendix',action='store_true')
    lane.add_argument('--aux-ablation',action='store_true')
    return p.parse_args(argv)


def _public_output(a,lane):
    name = 'results_cpu_v8_kidney.json' if lane=='icmr_kidney' else 'results_cpu_v8_appendix.json'
    public_tmp = Path(gettempdir())
    source = a.results if a.results is not None else Path(mkdtemp(prefix='renal4d-',dir=unsynced_path(public_tmp,ROOT)))/name
    path = unsynced_path(source,ROOT)
    if (path.name!=name or path.exists() or 'pan_optn_private_work' in (x.casefold() for x in path.parts)):
        raise ValueError('use a fresh public staging receipt with its registered filename')
    path.parent.mkdir(parents=True,exist_ok=True)
    return path


def _private_output(a):
    base = unsynced_path(a.work_dir,ROOT,private_root=approved_private_root())
    if base.parent!=approved_private_root().resolve() or not re.fullmatch(r'\d{8}T\d{6}Z(?:-[A-Za-z0-9_-]+)?',base.name):
        raise ValueError('choose a fresh timestamped run directory directly under the approved private root')
    name = ('v8_clock_audit.json' if a.mode=='audit' else 'v8_aux_ablation.json' if a.aux_ablation else
            'results_a100_v8.json' if a.mode=='train_a100' else 'results_cpu_registry_v8.json')
    path = unsynced_path(a.results or base/name,ROOT,private_root=base)
    if path.parent!=base or path.name!=name or path.exists() or (base/'checkpoints-v7').exists():
        raise ValueError('private result or checkpoints already exist; choose fresh private work')
    return private_dir(base,ROOT),path


def _finish(result,path,start):
    result['verification'].update(verify_frozen())
    if result['configuration'].get('protocol')=='renal4d-v8.1-retrospective':
        current = v8_1_bundle_fingerprint()
    else:
        current = fingerprint()
    if result['configuration']['code_sha256']!=current:
        raise ValueError('executable or protocol changed during the locked run')
    result['resources'] = {'wall_seconds':perf_counter()-start,'peak_rss_bytes':_peak_rss_bytes()}
    if result['configuration']['analysis_lane']=='icmr_kidney':
        result['gates'] = renal_public_gates(result)
    atomic_json(path,validate_receipt(result))


def _public(a,result,path,names,allowed,legacy,cfg,start):
    for name in names:
        print(f'Renal-4D {name}: starting',flush=True)
        try:
            record = public_study(name,legacy,cfg,a.uci_archive)
        except (URLError, TimeoutError, ConnectionError) as exc:
            record = {'status':'blocked','reason':f'registered public source unavailable ({type(exc).__name__})'}
        result['cohorts'][name] = record
        atomic_json(path,validate_receipt(result))
        print(f"Renal-4D {name}: {record['status']}",flush=True)
        gc.collect()
    if set(names)==set(allowed) and all(result['cohorts'][n]['status']=='measured' or n in BLOCKED_PUBLIC for n in allowed):
        result['status'] = 'completed'
    if not numerical_pools_are_single():
        raise RuntimeError('public benchmark requires one thread per loaded numerical pool')
    _finish(result,path,start)
    print(f'Public staging: {path}',flush=True)
    if set(names)!=set(allowed):
        return 0
    if result['status']!='completed':
        return 2
    return 0 if all(v['pass'] is True for v in result.get('gates',{}).values()) else 3


def main(argv=None):
    start = perf_counter()
    a = parse(argv)
    if not numerical_pools_are_single():
        raise RuntimeError('single-thread numerical pools are required before benchmark work')
    if a.protocol == 'v8.1':
        if not a.public_only or a.no_public:
            raise ValueError('v8.1 is a public retrospective lock; private work keeps the v8 protocol')
        document = json.loads((HERE/'protocol_v8_1.json').read_text(encoding='utf-8'))
        legacy,cfg = protocol_config(document)
        cfg['protocol_sha256'] = sha256(HERE/'protocol_v8_1.json')
    else:
        legacy,cfg = configurations()
    checked = verify_frozen()
    if a.mode=='smoke':
        from v7_sota.training import preflight
        report = dict(preflight(a.device,a.bf16,cfg),**checked)
        report.update(wall_seconds=perf_counter()-start,peak_rss_bytes=_peak_rss_bytes())
        print(json.dumps(report,sort_keys=True))
        return 0
    gpu = a.mode=='train_a100'
    if (gpu and (a.device!='cuda' or not a.bf16 or a.seeds!=5 or not a.no_public)) or (
            not gpu and (a.device!='cpu' or a.bf16 or a.seeds!=1)):
        raise ValueError('train_a100 requires --device cuda --bf16 --seeds 5 --no-public; CPU uses one seed')
    locked = cfg['renal_4d']
    if a.torch_budget is not None and (a.public_only or gpu or a.torch_budget!=locked['torch_budget_cpu']):
        raise ValueError('CPU fit budget must equal the retrospective lock')
    restricted = (a.star_archives,a.audit_zip,a.work_dir,a.v6_cache,a.clock_contract,a.clock_sensitivity,a.aux_ablation)
    if a.public_only:
        if a.mode!='pilot' or any(restricted) or (a.legacy_appendix and a.uci_archive is not None):
            raise ValueError('public-only pilot cannot accept private inputs, or mix appendix and kidney controls')
        lane = 'legacy_appendix' if a.legacy_appendix else 'icmr_kidney'
        allowed = APPENDIX if a.legacy_appendix else (*KIDNEY_PUBLIC,*BLOCKED_PUBLIC)
        names = tuple(dict.fromkeys(a.cohort or allowed))
        if not set(names)<=set(allowed):
            raise ValueError('public cohort is outside the specified lane')
        kind,scope = 'public_benchmark','public'
        path = _public_output(a,lane)
    else:
        if not a.no_public or not all(restricted[:4]) or a.cohort or a.uci_archive or a.legacy_appendix:
            raise ValueError('private work requires --no-public, four ZIPs, audit ZIP, read-only cache and private work')
        if a.aux_ablation and (a.mode!='pilot' or a.clock_sensitivity):
            raise ValueError('auxiliary ablation is a separate strict-clock CPU pilot')
        lane = 'aux_ablation' if a.aux_ablation else 'renal_only'
        kind,scope = ('prefit_audit' if a.mode=='audit' else 'registry_fit'),'registry-private'
        free = require_host_ram(locked) if not gpu else None
        guard = RssGuard(locked['memory_guard_gib'],interval_seconds=locked['memory_check_seconds']) if not gpu else None
        if gpu:
            # Fail on unsupported hardware/runtime before opening any registry input or making a run directory.
            from v7_sota.training import preflight

            accelerator = preflight(a.device, a.bf16, cfg)
        paths = tuple(unsynced_path(p,ROOT,must_exist=True) for p in a.star_archives)
        archive = unsynced_path(a.audit_zip,ROOT,must_exist=True)
        cache = unsynced_path(a.v6_cache,ROOT,must_exist=True)
        base,path = _private_output(a)
        for p in (*paths,archive,cache):
            if p.is_relative_to(base) or base.is_relative_to(p):
                raise ValueError('restricted outputs cannot overlap raw inputs or the frozen cache')
    cfg['analysis_lane'] = lane
    v81 = a.protocol=='v8.1'
    protocol_file = HERE/('protocol_v8_1.json' if v81 else 'protocol.json')
    code_sha = v8_1_bundle_fingerprint() if v81 else fingerprint()
    result = {'schema':SCHEMA,'stage':'a100' if gpu else 'cpu','scope':scope,'status':'partial','cohorts':{},
              'configuration':{'code_sha256':code_sha,
                               'protocol_sha256':sha256(protocol_file),
                               'protocol':cfg.get('protocol_name','v8'),
                               'seeds':[legacy['seed']+i for i in range(a.seeds)],'analysis_lane':lane,
                               'evaluation':locked['evaluation']},
              'verification':dict(checked,registry='not run',run_kind=kind),'environment':environment()}
    if a.public_only:
        return _public(a,result,path,names,allowed,legacy,cfg,start)

    cfg['registry']['clinical_clock_sensitivity'] = a.clock_sensitivity
    result['configuration']['clinical_clock_sensitivity'] = a.clock_sensitivity
    if a.clock_contract is not None:
        contract = unsynced_path(a.clock_contract,ROOT,private_root=base,must_exist=True)
        spec = json.loads(contract.read_text(encoding='utf-8'))
        if not spec.keys()<={'aux_clock_rules','baseline_control_clock','verified_crossmatch_clock','waitlist_clock','donor_control_clocks'}:
            raise ValueError('only documented clock mappings may override the locked protocol locally')
        cfg['registry'].update(spec)
        result['configuration']['local_clock_sha256'] = sha256(contract)
    if free is not None:
        result['environment']['host_free_physical_kib_before_admission'] = free
    from v7_sota.registry_inputs import open_registry
    admission_only = a.mode=='audit'
    arrays,audit,source = open_registry(paths,archive,base,cache,legacy,cfg,gpu,admission_only=admission_only,guard=guard)
    result['audit'] = audit
    result['verification'].update(registry='locked v6 arrays verified read-only',input_identity=source)
    if admission_only:
        if arrays is not None or audit['prefit']['status']!='completed':
            raise AssertionError('admission-only census did not complete')
        _finish(result,path,start)
        print('Private admission-only receipt written',flush=True)
        return 0
    atomic_json(path,validate_receipt(result))
    gc.collect()
    if gpu:
        result['environment'].update(accelerator)
    else:
        from v7_sota.training import preflight

        result['environment'].update(preflight(a.device,a.bf16,cfg))
    if guard is not None:
        guard(force=True)
    from v7_sota.registry import registry_aux_ablation,registry_studies,renal_config
    if a.aux_ablation:
        result['ablation'] = registry_aux_ablation(arrays,legacy,cfg,base,result['configuration'],source,a.device,a.bf16,
                                                    result['configuration']['seeds'],guard=guard)
    else:
        options = renal_config(cfg,'ABL_RENAL_ONLY',a.device)
        result['cohorts'] = registry_studies(arrays,legacy,options,base,result['configuration'],source,a.device,a.bf16,
                                            result['configuration']['seeds'],guard=guard)
        if all(result['cohorts'][n]['status']=='measured' for n in (*RENAL_TRAIN,*RENAL_EVAL)):
            result['status'] = 'completed'
        peak = guard(force=True) if guard is not None else None
        result['gates'] = renal_registry_gates(result['cohorts'],peak,locked)
    if not numerical_pools_are_single():
        raise RuntimeError('numerical pools changed during the private fit')
    _finish(result,path,start)
    print('Private research receipt written; no restricted aggregates printed',flush=True)
    return 0


if __name__=='__main__':
    try:
        sys.exit(main())
    except MemoryError as exc:
        print(str(exc),file=sys.stderr)
        sys.exit(4)
