import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


COHORTS = {'kidney', 'living', 'thoracic90', 'thoracic365', 'thoracic_transfer', 'thoracic_cni', 'liver',
           'recovery', 'UAE', 'Yozgat_phase', 'Yozgat_week', 'Gut', 'Oral', 'Serum',
           'GSE131179', 'GSE230858', 'GSE275824', 'GSE142667', 'GSE75693', 'UCI_CKD'}
FORBIDDEN = {'rows', 'raw_rows', 'predictions', 'subjects', 'patient_ids', 'donor_ids', 'trr_id_code',
             'trr_fol_id_code', 'pt_code', 'donor_id', 'ids', 'weights', 'date', 'features', 'checkpoint'}


NEURAL = {'kidney','living','thoracic90','thoracic365','liver'}
DIAG = {'GSE131179','GSE230858','GSE275824'}
COMPOSITION = {'Gut','Oral','Yozgat_phase','Yozgat_week'}
FIELDS = {
    'UCI_CKD': 'source_sha256 n positive ambiguous_fields trailing_comma_rows ridge_auc boost_auc scope',
    'Serum': 'specimens n_groups exact_sample_overlap metadata_sha256 NEG POS',
    'recovery': 'recovered non_recovered overlap dcd_recovered kidney_use_recorded recovery_kidney_use_unknown hypothetical_use_lower hypothetical_use_upper kpd_matched_deceased_donors kpd_thoracic_shared_deceased_donors kpd_liver_shared_deceased_donors non_recovered_ancillary propensity',
    'thoracic_cni': 'n_candidate_intervals n_overlap_intervals era_comparisons arms adjusted_tac_minus_csa scope',
    'thoracic_transfer': 'folds source_calibrated target_calibrated scope',
}
STUDY = 'n components labelled_survival source_events competing_events fold_sizes lab_intervals risk binary support_notes'


def _keys(record, allowed, required):
    if (not isinstance(record, dict) or not set(record) <= set(allowed.split())
            or not set(required.split()) <= set(record)):
        raise ValueError('aggregate record does not match the registered result schema')


def _scalars(record):
    if any(v is not None and type(v) not in (float,int) for v in record.values()):
        raise ValueError('only scalar estimates and denominators are publishable')


def _study(record,arms,extra=''):
    _keys(record,'status '+STUDY+' '+extra,'status '+STUDY)
    if record['status']!='measured':
        raise ValueError('invalid measured study metrics')
    metrics = 'n cases controls unknown auc ipcw_brier hajek_brier effective_support'
    labs = 'n covered coverage n_components covered_components width_mg_dl min_lower max_upper'
    for section in ('risk','binary'):
        endpoint = r'[0-9]+' if section=='risk' else r'endpoint[0-9]+'
        for name,block in record[section].items():
            if not re.fullmatch(endpoint,name):
                raise ValueError('unregistered endpoint')
            names = ' '.join(sorted(arms))
            shapes = names+(' folds' if section=='risk' else '')
            _keys(block,shapes,shapes)
            for method in arms:
                x = block[method]
                _keys(x,metrics+' mate_evaluation',metrics)
                _scalars({k:v for k,v in x.items() if k!='mate_evaluation'})
                if 'mate_evaluation' in x:
                    _keys(x['mate_evaluation'],'discordant_pairs accuracy','discordant_pairs accuracy')
                    _scalars(x['mate_evaluation'])
    for name,block in record['lab_intervals'].items():
        if not re.fullmatch(r'lab[0-9]+',name):
            raise ValueError('unregistered lab endpoint')
        spec = 'fixed cqr component_macro_width_delta_ci95'
        _keys(block,spec,spec)
        for method in ('fixed','cqr'):
            _keys(block[method],labs,labs)
            _scalars(block[method])
    _scalars(record['support_notes'])


def _cohort_schema(name, record, stage, seeds):
    if record.get('status') == 'blocked':
        extra = FIELDS['Serum'] if name == 'Serum' else ''
        _keys(record, 'status reason '+extra, 'status reason')
        if name == 'Serum':
            for k in ('NEG','POS'):
                if k in record:
                    _keys(record[k], 'matched_specimens n_features sha256', 'matched_specimens n_features sha256')
        return
    if stage == 'a100' and name in NEURAL:
        fields = 'status n components comparators seed_runs seed_mean ensemble'
        _keys(record,fields,fields)
        _study(record['comparators'],{'ridge','boost'})
        _study(record['ensemble'],{'neural'})
        _keys(record['seed_mean'],'risk binary lab_intervals','risk binary lab_intervals')
        for section,notes in record['seed_mean'].items():
            if set(notes)!=set(record['ensemble'][section]):
                raise ValueError('seed means do not match the ensemble endpoints')
            fields0 = 'width_mg_dl coverage' if section=='lab_intervals' else 'auc ipcw_brier hajek_brier'
            for v in notes.values():
                _keys(v,fields0,fields0)
                _scalars(v)
        if not isinstance(record['seed_runs'],list) or len(record['seed_runs'])!=len(seeds):
            raise ValueError('accelerator results must include every configured seed')
        for run in record['seed_runs']:
            _keys(run,'seed metrics','seed metrics')
            _study(run['metrics'],{'neural'})
            for section in ('risk','binary','lab_intervals'):
                if set(run['metrics'][section])!=set(record['ensemble'][section]):
                    raise ValueError('ensemble and per-seed scoring cohorts differ')
        if sorted(run['seed'] for run in record['seed_runs'])!=sorted(seeds):
            raise ValueError('accelerator seed results do not match configuration')
        return
    if name in NEURAL:
        fields, required = STUDY, STUDY
    elif name == 'UAE':
        fields = STUDY + ' unit source_people source_sha256 lower_time'
        required = fields
    elif name in DIAG:
        fields = 'source_sha256 people specimens positive n_features v6_auc matched_ridge_auc candidate1_auc_descriptive candidate2_auc_descriptive v6_brier paired_delta_ci95 selector_counts'
        required = fields
    elif name in COMPOSITION:
        fields = 'source_sha256 people n_profiles n_features selected_candidate_counts conformal tv_radius_person_mean all_ordered day5_to_day6'
        required = fields.removesuffix(' day5_to_day6')
    elif name in FIELDS and name != 'Serum':
        fields = required = FIELDS[name]
    else:
        raise ValueError('no measured schema for blocked accession')
    _keys(record,'status '+fields,'status '+required)
    if name in NEURAL or name=='UAE':
        _study(record,{'ridge','boost'},'unit source_people source_sha256 lower_time' if name=='UAE' else '')
    if name=='recovery':
        p = 'n n_common_complete n_scored n_overlap n_observed_overlap lower upper recovery_auc ipw_overlap_use effective_support ipw_sensitivity_lower ipw_sensitivity_upper'
        _keys(record['propensity'],p,p)
        _scalars(record['propensity'])
    if name=='thoracic_cni':
        p = 'eligible_intervals lab_observed effective_support ipw_mean_next_scr_change aiptw_mean_next_scr_change'
        guides = [record,*[g for g in record['era_comparisons'].values() if g is not None]]
        for g in guides:
            _keys(g['arms'],'csa tac','csa tac')
            for a in g['arms'].values():
                _keys(a,p,p)
                _scalars(a)


def validate_result(out):
    if (set(out) - {'schema', 'stage', 'status', 'cohorts', 'audit', 'environment', 'verification', 'configuration'}
            or out.get('schema') != 'pan-optn-v6' or out.get('stage') not in {'cpu', 'a100'}
            or out.get('status') not in {'completed', 'partial', 'pending'} or not isinstance(out.get('cohorts'), dict)
            or not set(out['cohorts']) <= COHORTS):
        raise ValueError('invalid release envelope')
    if out['status'] == 'pending' and (out['cohorts'] or out['stage'] != 'a100'):
        raise ValueError('pending A100 result cannot contain measured cohorts')
    if out['status'] == 'completed' and not out['cohorts']:
        raise ValueError('completed result has no measured cohorts')
    seeds = out.get('configuration',{}).get('seeds',[])
    if out['stage']=='a100' and out['status']!='pending':
        env = out.get('environment',{})
        if (not isinstance(seeds,list) or len(seeds)!=5 or any(type(s) is not int for s in seeds) or len(set(seeds))!=5
                or env.get('bf16_preflight') is not True or 'A100' not in env.get('gpu_name','')
                or env.get('torch_parity',{}).get('device')!='cuda'):
            raise ValueError('GPU publication requires recorded A100 preflight and five seeds')
        if out['status']=='completed' and any(out['cohorts'].get(k,{}).get('status')!='measured' for k in NEURAL):
            raise ValueError('completed A100 result is missing required measured tasks')
    for name,record in out['cohorts'].items():
        if not isinstance(record, dict) or record.get('status') not in {'measured', 'blocked'}:
            raise ValueError('each cohort needs an explicit measured or blocked status')
        _cohort_schema(name,record,out['stage'],seeds)
    list_caps = {'seeds':5,'seed_runs':5,'fold_sizes':5,'parts':4,'absent_dat':31,'coverage_bounds':2,
                 'paired_delta_ci95':2,'delta_vs_v4_ci95':2,'component_macro_width_delta_ci95':2}
    def scan(value, context=''):
        if isinstance(value, dict):
            for k, v in value.items():
                if not re.fullmatch(r'[A-Za-z0-9_.+% /()–<>=-]{1,120}', k) or k.casefold() in FORBIDDEN:
                    raise ValueError('participant or unsupported result key')
                scan(v,k)
        elif isinstance(value, list):
            if context not in list_caps or len(value)>list_caps[context]:
                raise ValueError('unregistered array in aggregate result')
            if context in ('parts','seed_runs'):
                fields = 'name sha256 files' if context=='parts' else 'seed metrics'
                for v in value:
                    _keys(v,fields,fields)
                    scan(v)
            else:
                if any(isinstance(v,(dict,list)) for v in value):
                    raise ValueError('non-aggregate array in result')
                for v in value:
                    scan(v)
        elif not isinstance(value, (type(None), str, int, float, bool)):
            raise ValueError('non-JSON result type')
    scan(out)
    json.dumps(out, allow_nan=False)
    return out


def atomic_json(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', newline='\n', delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(record, f, sort_keys=True, indent=2, allow_nan=False)
            f.write('\n')
        except (TypeError, ValueError):
            f.close()
            tmp.unlink()
            raise
    tmp.replace(path)
