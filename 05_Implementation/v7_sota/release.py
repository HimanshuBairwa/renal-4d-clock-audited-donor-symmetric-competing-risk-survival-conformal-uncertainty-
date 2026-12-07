from hashlib import sha256
import importlib.metadata
import json
from math import isfinite
from pathlib import Path
import platform
import re
from time import monotonic, perf_counter

from v6_pan_optn.archives import sha256 as file_hash
from v6_pan_optn.public import PUBLIC
from v8_renal.lanes import APPENDIX, BLOCKED_PUBLIC, KIDNEY_PUBLIC, RENAL_EVAL, RENAL_TRAIN, unsynced_path


ROOT = Path(__file__).resolve().parents[2]
IMPL = ROOT/'05_Implementation'
UNIFIED = ROOT/'06_Experiments'/'Unified'
HERE = UNIFIED/'v7_a100'
V4 = '5deecf2d9eadef54b26bdf80fd61f0c528e5ad8dbb9b010e7efbd14524e29412'
CONTRACTS = {
    '05_Implementation/v5_frontier': 'b5d435b53e2d60eb63f524550cc3ec1e16c5526d4c9f24fedc4b155748c0e8b1',
    '05_Implementation/v6_pan_optn': 'abfddc6d039e058e3ff9116e8165db9affb41980ff0fcdbc97e90f4571568bd4',
    '06_Experiments/Unified/v5_a100': '08c360c78cdb45e6c59aaeccf7b0301b6ca187ec4cc6c0ad9554a09835f6dc84',
    '06_Experiments/Unified/v6_a100': '4674b372dc29f5cd35ce31fba85d4358dce9a0d4ccb01b2c87ac533c3f4bfe2c',
}
FAMILIES = ('kidney','living','thoracic90','thoracic365','liver','recovery')
REGISTRY = (*FAMILIES,'thoracic_cni','thoracic_transfer')
QUARANTINE = {'GSE142667','GSE75693','Serum'}
SCHEMA = 'pan-optn-v7'
ASSAY_SCALE = {'GSE230858': 'positive_panel', 'GSE131179': 'fpkm', 'GSE275824': 'native_array'}
RUN_KINDS = ('public_benchmark', 'prefit_audit', 'registry_fit')


def hash_files(paths):
    return sha256('\n'.join(p.name+':'+file_hash(p) for p in sorted(paths)).encode()).hexdigest()


def verify_frozen():
    manifest = UNIFIED/'V4_ARTIFACTS.sha256'
    lines = manifest.read_text(encoding='utf-8').splitlines()
    if file_hash(manifest)!=V4 or len(lines)!=68:
        raise ValueError('v4 freeze manifest changed')
    for line in lines:
        name,digest = line.rsplit(':',1)
        if file_hash(ROOT/name)!=digest:
            raise ValueError('frozen comparator changed: '+name)
    verified = {}
    for folder,stamp in CONTRACTS.items():
        files = [p for p in (ROOT/folder).iterdir() if p.is_file() and p.suffix in {'.py','.json','.txt'}
                 and not p.name.startswith('results_')]
        if hash_files(files)!=stamp:
            raise ValueError('frozen executable directory changed: '+folder)
        verified[folder] = len(files)
    return {'v4_files_verified':len(lines),'v4_manifest_sha256':V4,'v5_v6_files_verified':verified}


def fingerprint():
    paths = [*Path(__file__).parent.glob('*.py'), *(IMPL/'v8_renal').glob('*.py'),
             HERE/'run_v7.py', HERE/'protocol.json']
    return sha256('\n'.join(f'{p.relative_to(ROOT).as_posix()}:{file_hash(p)}' for p in sorted(paths)).encode()).hexdigest()


def v8_1_bundle_fingerprint(protocol=None):
    """Provenance hash for the v8.1 executables, protocols and synthetic worker figure input."""
    protocol = HERE/'protocol_v8_1.json' if protocol is None else Path(protocol)
    paths = [*Path(__file__).parent.glob('*.py'), *(IMPL/'v8_renal').glob('*.py'),
             HERE/'run_v7.py', HERE/'v7_publish.py', HERE/'v8_publication_suite.py',
             HERE/'run_v8_workers.py', HERE/'renal_worker.py', HERE/'synthetic_worker_isolation.json',
             HERE/'protocol.json', protocol]
    return sha256('\n'.join(f'{p.relative_to(ROOT).as_posix()}:{file_hash(p)}' for p in sorted(paths)).encode()).hexdigest()


PROTOCOL_V8_1 = 'renal4d-v8.1-retrospective'
V8_RECIPES = {'GSE131179': 'identity_lean3', 'GSE230858': 'identity_lean3',
              'GSE275824': 'protected_native_array', 'UAE': 'clinical_hinge_RateFit', 'UCI_CKD': 'canonical_frozen'}
_CANDIDATE_KEYS = {
    'GSE230858': ({'anchor', 'candidate', 'balance_weight', 'pairs', 'min_positive_fraction', 'balance_C',
                   'relative_pseudomass', 'fallback'}, {'pairs', 'min_positive_fraction'}),
    'GSE131179': ({'anchor', 'candidate', 'prior', 'gain_folds', 'tau', 'temp_folds', 'temp_bounds',
                   'temp_penalty', 'support_fallback', 'gate_auc_floor', 'gate_brier_ceiling'},
                  {'prior', 'gain_folds', 'temp_folds', 'temp_bounds', 'temp_penalty'}),
    'UAE': ({'risk_candidate', 'control', 'hinges', 'hinge_scale', 'interactions', 'event_l2', 'censor_l2',
             'legacy_auc_low_ci', 'legacy_brier_high_ci', 'bootstrap_draws', 'bootstrap_seed',
             'lower_alpha', 'min_cal_components_per_tier', 'tier_survival_mass_quantile'},
            {'hinges', 'hinge_scale', 'event_l2', 'censor_l2', 'lower_alpha', 'min_cal_components_per_tier'}),
    'GSE275824': ({'primary', 'lean3_identity'}, set()),
    'UCI_CKD': ({'primary', 'analysis', 'audit_plan'}, set()),
}


def protocol_config(protocol):
    """Validate a v8.1 protocol document against the registered recipe set and derive run options.

    Unknown cohorts, unknown recipe signatures or unknown candidate keys fail closed. Every value
    that can change a public score must be recorded here; nothing falls back to a default.
    """
    if not isinstance(protocol, dict) or protocol.get('schema')!=PROTOCOL_V8_1:
        raise ValueError('not a registered v8.1 protocol document')
    legacy,cfg = configurations()
    cfg = json.loads(json.dumps(cfg))
    if protocol.get('seed')!=legacy['seed']:
        raise ValueError('v8.1 must reuse the locked legacy seed')
    if protocol.get('no_production_selection_after_lock') is not True:
        raise ValueError('v8.1 requires the no-selection-after-lock declaration')
    base = protocol.get('cohort_recipes')
    if not isinstance(base, dict):
        raise ValueError('v8.1 is missing the cohort recipe directory')
    unknown = set(base)-set(V8_RECIPES)
    if unknown:
        raise ValueError('unknown cohort in registry: '+','.join(sorted(unknown)))
    overrides = protocol.get('public_overrides') or {}
    signatures = overrides.get('recipe_signatures')
    if not isinstance(signatures, list) or not signatures:
        raise ValueError('v8.1 declares no public override signatures')
    allowed = set(V8_RECIPES.values()) | set(signatures)
    candidates = protocol.get('candidate_recipes') or {}
    for name, recipe in base.items():
        if recipe not in allowed:
            raise ValueError(f'unknown recipe for {name}: {recipe!r}')
    missing = {'GSE131179', 'GSE230858', 'GSE275824', 'UAE', 'UCI_CKD'}-set(base)
    if missing:
        raise ValueError('v8.1 must cover every public kidney cohort: '+','.join(sorted(missing)))
    for name, spec in candidates.items():
        if name not in base or not isinstance(spec, dict):
            raise ValueError('candidate recipe outside the registered cohorts')
        required, fields = _CANDIDATE_KEYS.get(name, (set(), set()))
        unknown_keys = set(spec)-required
        if unknown_keys:
            raise ValueError(f'unknown recipe key in {name}: '+','.join(sorted(unknown_keys)))
        if not fields<=set(spec):
            raise ValueError(f'candidate recipe {name} is incomplete')
    for name, spec in candidates.items():
        if spec.get('candidate', spec.get('risk_candidate')) not in (None, *signatures):
            raise ValueError(f'unknown recipe signature declared for {name}')
        if name in base and spec.get('risk_candidate') not in (None,) and spec['risk_candidate'] != base[name]:
            raise ValueError('UAE cohort recipe and candidate recipe disagree')
    uae = candidates.get('UAE', {})
    penalties = cfg['survival']['rate_penalties']
    if uae and (uae.get('event_l2')!=penalties[0] or uae.get('censor_l2')!=penalties[1]):
        raise ValueError('UAE event/censor penalties must reuse the locked rate penalties')
    if uae and uae.get('hinges')!=[45., 60., 75., 90.]:
        raise ValueError('UAE clinical hinges must match the prespecified KDIGO strata')
    if uae and (uae.get('legacy_auc_low_ci')!=-cfg['survival']['uae_auc_margin'] or
                uae.get('legacy_brier_high_ci')!=cfg['survival']['uae_noninf_delta']):
        raise ValueError('UAE non-inferiority margins cannot be redefined by v8.1')
    g13 = candidates.get('GSE131179', {})
    frozen_gates = cfg['diagnosis']['gates']['GSE131179']
    if g13 and (g13.get('gate_auc_floor')!=frozen_gates['auc_floor'] or
                g13.get('gate_brier_ceiling')!=frozen_gates['brier_ceiling']):
        raise ValueError('GSE131179 gates cannot be redefined by v8.1')
    cfg['protocol_name'] = PROTOCOL_V8_1
    cfg['analysis_lane'] = 'icmr_kidney'
    cfg['candidate_recipes'] = candidates
    cfg['cohort_recipes'] = base
    return legacy,cfg


def configurations():
    legacy = json.loads((UNIFIED/'v6_a100'/'protocol.json').read_text(encoding='utf-8'))
    cfg = json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    for key in ('band_grid','lower_grid'):
        grid = cfg['survival'][key]
        if not grid or grid[0]<0. or grid[-1]!=1. or any(a>=b for a,b in zip(grid,grid[1:])):
            raise ValueError('survival candidate grid must be nested and end with full support')
    if len(cfg['survival']['asymmetry'])!=2 or min(cfg['survival']['asymmetry'])<=0.:
        raise ValueError('asymmetric bands need positive left and right expansion rates')
    return legacy,cfg


def environment():
    from threadpoolctl import threadpool_info

    out = {'python':platform.python_version(),'platform':platform.system(),'processor':platform.processor(),
           'numerical_pools':[{'api':v['internal_api'],'threads':v['num_threads']} for v in threadpool_info()]}
    for lib in ('numpy','scipy','pandas','scikit-learn','torch','matplotlib'):
        try:
            out[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            out[lib] = None
    return out


def _aggregate(value):
    if isinstance(value, dict):
        for k,v in value.items():
            if not isinstance(k,str) or k.casefold() in {'patient_id','patient_ids','donor_id','donor_ids','pt_code',
                                                         'trr_id_code','trr_fol_id_code','raw_rows','predictions','checkpoint','ids'}:
                raise ValueError('row-level records are not allowed in receipts')
            _aggregate(v)
    elif isinstance(value, list):
        if len(value)>96:
            raise ValueError('unexpected row-valued list in aggregate receipt')
        for v in value:
            _aggregate(v)
    elif value is not None and not isinstance(value,(str,int,float,bool)):
        raise ValueError('receipt entries must be JSON scalars or registered aggregates')
    elif isinstance(value,float) and not isfinite(value):
        raise ValueError('nonfinite estimates must be reported as unavailable')


def validate_receipt(out):
    if out['schema']!=SCHEMA or out['stage'] not in {'cpu','a100'} or out['status'] not in {'partial','completed','pending'}:
        raise ValueError('not a v7 receipt')
    kind = out.get('verification',{}).get('run_kind')
    if kind not in RUN_KINDS:
        raise ValueError('receipt must record one registered verification run kind')
    scope = out['scope']
    if scope not in {'public','registry-private'} or (scope=='public' and out['stage']!='cpu'):
        raise ValueError('public CPU and private registry evidence must be separate')
    if scope=='public' and kind!='public_benchmark':
        raise ValueError('public receipts may only carry the public benchmark run kind')
    if scope=='registry-private' and kind=='public_benchmark':
        raise ValueError('private registry receipts cannot claim the public benchmark run kind')
    if out['status']=='completed' and kind=='prefit_audit':
        raise ValueError('an admission-only prefit audit cannot stand in as a fitted receipt')
    lane = out.get('configuration', {}).get('analysis_lane')
    if scope == 'public':
        by_lane = {None: PUBLIC, 'icmr_kidney': (*KIDNEY_PUBLIC, *BLOCKED_PUBLIC), 'legacy_appendix': APPENDIX}
    else:
        by_lane = {None: REGISTRY, 'renal_only': (*RENAL_TRAIN, *RENAL_EVAL), 'aux_ablation': RENAL_TRAIN}
    if lane not in by_lane:
        raise ValueError('analysis lane cannot cross the public/private boundary')
    allowed = set(by_lane[lane])
    if not set(out['cohorts'])<=allowed or (scope=='public' and (out['verification']['registry']!='not run' or 'audit' in out)):
        raise ValueError('cohorts or audits cannot cross the release boundary')
    for name, result in out['cohorts'].items():
        if result['status'] not in {'measured','blocked'} or (name in QUARANTINE and result['status']!='blocked'):
            raise ValueError('unverified cohort state')
        if scope=='public' and result['status']=='measured' and not re.fullmatch('[a-f0-9]{64}',result['source_sha256']):
            raise ValueError('measured public cohort missing source digest')
    if out['status']!='pending' and not re.fullmatch('[a-f0-9]{64}',out['configuration']['code_sha256']):
        raise ValueError('receipt is missing executable digest')
    if scope=='public' and out['status']=='completed' and (set(out['cohorts'])!=allowed or any(
            (name in QUARANTINE)!=(record['status']=='blocked') for name,record in out['cohorts'].items())):
        raise ValueError('completed public receipt requires all nine measured and three quarantined cohorts')
    if scope=='registry-private' and out['status']=='completed' and (set(out['cohorts'])!=allowed or
            any(v['status']!='measured' for v in out['cohorts'].values())):
        raise ValueError('completed registry receipt requires every registered study measured')
    _aggregate(out)
    return out


def _peak_rss_bytes():
    if platform.system()=='Windows':
        from ctypes import Structure, WinDLL, POINTER, byref, c_size_t, sizeof, wintypes, WinError

        class Counters(Structure):
            _fields_ = [('cb',wintypes.DWORD),('faults',wintypes.DWORD),('peak',c_size_t),('other',c_size_t*7)]

        kernel = WinDLL('kernel32',use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        memory = WinDLL('psapi',use_last_error=True).GetProcessMemoryInfo
        memory.argtypes = (wintypes.HANDLE,POINTER(Counters),wintypes.DWORD)
        memory.restype = wintypes.BOOL
        counters = Counters(cb=sizeof(Counters))
        if not memory(kernel.GetCurrentProcess(),byref(counters),counters.cb):
            raise WinError()
        return int(counters.peak)
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system()=='Darwin' else 1024))


class RssGuard:
    def __init__(self, limit_gib, *, interval_seconds):
        self.limit = int(limit_gib * (1 << 30))
        self.interval = float(interval_seconds)
        if self.limit <= 0 or self.interval <= 0:
            raise ValueError('RSS limits and check intervals must be positive')
        self.next_check = 0.
        self.peak_bytes = 0

    def __call__(self, *, force=False):
        now = monotonic()
        if force or now >= self.next_check:
            self.peak_bytes = max(self.peak_bytes, _peak_rss_bytes())
            self.next_check = now + self.interval
            if self.peak_bytes > self.limit:
                raise MemoryError(f'RSS guard exceeded ({self.peak_bytes} > {self.limit} bytes)')
        return self.peak_bytes


def free_physical_kib():
    if platform.system() == 'Windows':
        from ctypes import Structure, WinDLL, sizeof, byref, c_ulonglong, wintypes, WinError

        class Memory(Structure):
            _fields_ = [('size', wintypes.DWORD), ('load', wintypes.DWORD), ('total', c_ulonglong),
                        ('available', c_ulonglong), ('other', c_ulonglong*5)]

        info = Memory(size=sizeof(Memory))
        if not WinDLL('kernel32', use_last_error=True).GlobalMemoryStatusEx(byref(info)):
            raise WinError()
        return info.available // 1024
    if platform.system() == 'Linux':
        fields = dict(row.split(':', 1) for row in Path('/proc/meminfo').read_text().splitlines())
        return int(fields['MemAvailable'].split()[0])
    raise RuntimeError('physical memory preflight is unavailable on this host')


def require_host_ram(options):
    free = free_physical_kib()
    minimum = options['host_min_free_kib'] + options['host_safety_kib']
    if free < minimum:
        raise MemoryError(f'private run not launched: {free} KiB free physical memory; requires {minimum} KiB')
    return free


def numerical_pools_are_single():
    from threadpoolctl import threadpool_info
    return all(v['num_threads']==1 for v in threadpool_info())


def renal_public_gates(receipt):
    cohorts = receipt['cohorts']
    if (receipt.get('configuration',{}).get('analysis_lane')!='icmr_kidney' or
            not set(cohorts)<=set((*KIDNEY_PUBLIC,*BLOCKED_PUBLIC))):
        raise ValueError('kidney gates accept only the registered public renal lane')
    out = {}
    for n in KIDNEY_PUBLIC[:3]:
        gates = cohorts.get(n,{}).get('gates',{})
        for label,metric,key,bound in (('AUC','auc','auc_gate','min_auc'),('BRIER','brier','brier_gate','max_brier'),
                                       ('LOGLOSS','component_weighted_log_loss','ll_gate','max_log_loss')):
            row = {'pass':gates.get(key),'observed':cohorts.get(n,{}).get(metric,{}).get('v7'),
                   'threshold':gates.get('thresholds',{}).get(bound)}
            out[f'G_DIAG_{n}_{label}'] = row
    uae = cohorts.get('UAE',{})
    pair = uae.get('paired_ridge_60',{})
    mond = uae.get('mondrian_high_risk',{})
    out.update(G_UAE_BRIER_NONINF={'pass':pair.get('brier_gate'),'ci95':pair.get('brier_ci95'),
                                   'threshold':pair.get('noninferiority_margin')},
               G_UAE_AUC_NONINF={'pass':pair.get('auc_gate'),'ci95':pair.get('auc_ci95')},
               G_UAE_MONDRIAN={'pass':mond.get('gate'),'observed':mond.get('high_risk_cap_only_rows'),'threshold':0})
    uci = cohorts.get('UCI_CKD',{})
    ref = uci.get('audit_only',{}).get('frozen_v6_baseline',{})
    out['G_UCI_CONTROL'] = {'pass':(bool(ref and all(uci[k]==ref[k] for k in ('source_sha256','ridge_auc','boost_auc')))
                                   if uci.get('status')=='measured' else None)}
    out['G_QUARANTINE'] = {'pass':(all(cohorts[n].get('code')=='unverified_grouping' and cohorts[n]['status']=='blocked'
                                       for n in BLOCKED_PUBLIC) if all(n in cohorts for n in BLOCKED_PUBLIC) else None)}
    check = receipt.get('verification',{})
    n4 = check.get('v4_files_verified',0)
    n56 = sum(check.get('v5_v6_files_verified',{}).values())
    out['G_FROZEN'] = {'pass':n4==68 and n56==52 and check.get('v4_manifest_sha256')==V4,
                       'observed':n4+n56,'threshold':120}
    return out


def renal_registry_gates(cohorts, peak, opts):
    kidney = cohorts.get('kidney',{})
    paired = kidney.get('risk',{}).get('365',{}).get('paired',{})
    def test(metric, side, operation):
        ci = [paired.get(n,{}).get(metric) for n in ('ridge','boost')]
        return all(operation(a[side]) for a in ci) if all(v is not None for v in ci) else None
    labs = kidney.get('lab_intervals',{}).get('ensemble',{})
    pooled = [z['metrics']['v7_excess']['simultaneous_coverage'] for z in labs.values() if 'v7_excess' in z['metrics']]
    mate = kidney.get('mates',{}).get('max_absolute_donor_term_gap')
    complete = all(cohorts.get(n,{}).get('status')=='measured' for n in RENAL_TRAIN+RENAL_EVAL)
    return {'G_RENAL_KIDNEY_ISC':{'pass':test('auc_ci95',0,lambda v:v>=-opts['renal_auc_margin'])},
            'G_RENAL_BRIER':{'pass':test('brier_ci95',1,lambda v:v<=opts['renal_brier_margin'])},
            'G_RENAL_LAB_CQR':{'pass':min(pooled)>=1.-opts['csc_alpha'] if pooled else None},
            'G_MATE_CANCEL':{'pass':mate==0. if mate is not None else None},
            'G_MEMORY':{'pass':peak<=int(opts['memory_guard_gib']*(1<<30)) if peak is not None and complete else None,
                        'peak_rss_bytes':peak}}


def write_publication_manifest(receipt_path, publisher_path, dest):
    """Write a provenance manifest binding the receipt and publisher bytes by SHA-256."""
    receipt_path, publisher_path, dest = Path(receipt_path), Path(publisher_path), Path(dest)
    payload = json.loads(receipt_path.read_text(encoding='utf-8'))
    if payload.get('scope')!='public' or payload.get('verification',{}).get('run_kind')!='public_benchmark':
        raise ValueError('only a public benchmark receipt may be promoted')
    manifest = {'schema':'pan-optn-v7-publication','scope':'public',
                'receipt_sha256':file_hash(receipt_path),'publisher_sha256':file_hash(publisher_path),
                'code_sha256':payload.get('configuration',{}).get('code_sha256'),
                'protocol_sha256':payload.get('configuration',{}).get('protocol_sha256'),
                'status':payload.get('status')}
    dest.write_text(json.dumps(manifest,indent=1)+'\n',encoding='utf-8')
    return manifest


def uci_audit(path, opts):
    from collections import Counter

    if path is None or not Path(path).is_file():
        return {'status': 'blocked', 'reason': 'canonical UCI ARFF was not supplied'}
    path = Path(path)
    if path.name.casefold() != 'chronic_kidney_disease_full.arff' or file_hash(path) != opts['canonical_sha256']:
        raise ValueError('canonical UCI ARFF digest does not match the locked source')
    head, body = path.read_text(encoding='utf-8-sig').lower().split('@data', 1)
    fields = [s.strip().split(maxsplit=2)[1].strip("'") for s in head.splitlines() if s.strip().startswith('@attribute')]
    counts, missing = Counter(), Counter(dict.fromkeys(fields[:-1], 0))
    for line in body.splitlines():
        if not line.strip() or line.lstrip().startswith('%'):
            continue
        row = [v.strip() for v in line.split(',')]
        if len(row) == 26:
            row = row[:-1] if row[-1] == '' else row[:18] + ['?']*6 + [row[-1]]
        if len(row) != len(fields) or row[-1] not in {'ckd', 'notckd'}:
            raise ValueError('canonical UCI ARFF record disagrees with the frozen parser')
        counts[row[-1]] += 1
        missing.update(k for k, v in zip(fields[:-1], row[:-1]) if v in ('', '?'))
    n = sum(counts.values())
    if n != 400 or len(fields) != 25:
        raise ValueError('canonical UCI ARFF has changed shape')
    ref = json.loads((UNIFIED/'v6_a100'/'results_cpu_v6.json').read_text(encoding='utf-8'))['cohorts']['UCI_CKD']
    if ref['source_sha256'] != opts['canonical_sha256'] or ref['status'] != 'measured':
        raise ValueError('frozen UCI control reference does not match the audit source')
    return {'n': n, 'missingness': {k: v/n for k, v in missing.items()}, 'class_balance': dict(counts),
            'frozen_v6_baseline': {k: ref[k] for k in ('source_sha256', 'ridge_auc', 'boost_auc')}}


def public_study(name, legacy, cfg, uci_archive):
    from v5_frontier.sources import load_composition, load_diagnosis, load_uae
    from v6_pan_optn.public import uci_benchmark
    v81 = cfg.get('protocol_name') == PROTOCOL_V8_1
    if name in QUARANTINE:
        if cfg.get('analysis_lane') == 'icmr_kidney':
            return {'status':'blocked','code':'unverified_grouping','reason':'missing verified specimen-to-recipient crosswalk'}
        if name!='Serum':
            return {'status':'blocked','reason':'missing verified specimen-to-recipient crosswalk'}
        path = UNIFIED/'v6_a100'/'results_cpu_v6.json'
        prior = json.loads(path.read_text(encoding='utf-8'))
        if prior['verification']['registry']=='not run':
            serum = prior['cohorts']['Serum']
            if serum['status']=='blocked' and {'metadata_sha256','NEG','POS'} <= serum.keys():
                return dict(serum,scope='prior public specimen-axis audit; not a new download, linkage, or fit')
        return {'status':'blocked','reason':'no verified recipient crosswalk or one-specimen-per-person statement'}
    start = perf_counter()
    if name == 'UCI_CKD':
        if uci_archive is None:
            return {'status':'blocked','reason':'canonical UCI ARFF was not supplied'}
        loaded = None
        audit = None
        if cfg.get('analysis_lane') == 'icmr_kidney':
            audit = uci_audit(unsynced_path(uci_archive, ROOT), cfg['uci'])
            if audit.get('status') == 'blocked':
                return audit
        result = dict(uci_benchmark(uci_archive,legacy),method='unchanged v6 cross-sectional control')
        if audit is not None:
            result['audit_only'] = audit
        if v81:
            from .uci_controls import uci_feature_audit
            spec = cfg['candidate_recipes'].get('UCI_CKD', {})
            plan = spec.get('audit_plan')
            if plan is None:
                raise ValueError('v8.1 UCI lane requires its registered audit plan')
            result['feature_audit'] = uci_feature_audit(unsynced_path(uci_archive, ROOT), cfg['uci'], plan)
    elif name == 'UAE':
        data = load_uae()
        loaded = perf_counter()
        if v81:
            from .survival import uae_risk_estimate
            spec = cfg['candidate_recipes']['UAE']
            result = uae_risk_estimate(data, legacy, cfg['survival'], cfg['cohort_recipes']['UAE'], spec)
        else:
            from .survival import uae_v7
            result = uae_v7(data,legacy,cfg['survival'])
    elif name.startswith('GSE'):
        from .diagnosis import diagnosis_benchmark
        data = load_diagnosis(name)
        loaded = perf_counter()
        extra = ({'recipe': cfg['cohort_recipes'][name], 'recipes': cfg['candidate_recipes']}
                 if v81 else {})
        result = diagnosis_benchmark(data,legacy,cfg['diagnosis'],primary_comparisons=6,
                                     assay_scale=ASSAY_SCALE[name],cohort=name, **extra)
        result['assay_scale'] = ASSAY_SCALE[name]
    else:
        from .composition import composition_benchmark
        data = load_composition(name)
        loaded = perf_counter()
        result = composition_benchmark(*data,legacy,cfg['composition'])
    end = perf_counter()
    result['resources'] = {'source_seconds':None if loaded is None else loaded-start,
                           'compute_seconds':None if loaded is None else end-loaded, 'total_seconds':end-start,
                           'process_peak_rss_since_start_bytes':_peak_rss_bytes()}
    return result
