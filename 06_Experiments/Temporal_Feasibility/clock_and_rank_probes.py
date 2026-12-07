"""Read-only research probes. No patient-level output; no disease model training.

Run with Python >=3.11, -I -B, from outside any downloaded archive.
`clock <ZIP path>`, `rank`, and `check` emit JSON to stdout only.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
from fractions import Fraction as F
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import platform
import re
import statistics
import zipfile


EXPECTED_SHA = 'f178dc45c1c2088866c7826972a302c2572187c601e22e47cf5129d593f2bf20'
EXPECTED_ROWS = 4_882_988
EXPECTED_KEYS = 596_670
EXPECTED_WIDTH = 131
ELIGIBLE_UNIQUE_DATES = 6
FIXED_INTERVAL_DAYS = 365
TOLERANCE_DAYS = 30


@lru_cache(maxsize=100_000)
def calendar_ordinal(text):
    match = re.fullmatch(r'(\d{1,2})/(\d{1,2})/(\d{4})(?: [\d:. APMapm+-]+)?', text)
    if match is None:
        raise ValueError('Unexpected date format; stop without printing a record.')
    month, day, year = map(int, match.group(1, 2, 3))
    return date(year, month, day).toordinal()


def previous_only(history):
    if len(history) != 4 or any(a >= b for a, b in zip(history, history[1:])):
        raise ValueError('Four increasing dates required')
    gaps = [b-a for a, b in zip(history, history[1:])]
    return {'fixed365': history[-1]+FIXED_INTERVAL_DAYS,
            'last_gap': history[-1]+gaps[-1],
            'median3_gap': history[-1]+statistics.median(gaps)}


def masked_predictions(dates, idx, include_future):
    # Every causal comparator receives the same four dates STRICTLY before the target.
    preds = previous_only(dates[idx-4:idx]); target = dates[idx]
    if include_future:
        preds['two_sided_midpoint'] = (dates[idx-1] + dates[idx+1]) / 2
    return {name: int(2*abs(value-target)) for name, value in preds.items()}


def summarize(errors):
    # Histogram keys are double days; no loss of half-day resolution for the midpoint.
    n = sum(errors.values()); indices = [(n-1)//2, n//2]; mid = []; count = 0
    if n == 0:
        raise ValueError('No eligible keys')
    for key in sorted(errors):
        nxt = count + errors[key]
        mid.extend(key for i in indices if count <= i < nxt)
        count = nxt
    assert len(mid) == 2
    return {'n': n, 'mae_days': round(sum(k*v for k, v in errors.items())/(2*n), 6),
            'median_abs_days': sum(mid)/4,
            'within_30_days_fraction': round(sum(v for k,v in errors.items() if k<=2*TOLERANCE_DAYS)/n, 6)}


def clock(path):
    with path.open('rb') as f: digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != EXPECTED_SHA:
        raise ValueError('Unrecognized release. A new file requires a fresh audit/protocol.')
    dates_by_key = defaultdict(list); n = 0
    with zipfile.ZipFile(path, 'r') as archive:
        matches = [m for m in archive.infolist() if PurePosixPath(m.filename).name=='KIDNEY_MALIG_FOLLOWUP_DATA.csv']
        if len(matches) != 1: raise ValueError('Expected exactly one ancillary table')
        with archive.open(matches[0]) as raw, io.TextIOWrapper(raw, encoding='utf-8-sig', newline='') as text:
            rows = csv.reader(text, strict=True); hdr = next(rows)
            assert len(hdr)==len(set(hdr))==EXPECTED_WIDTH
            i, j = hdr.index('TRR_ID_CODE'), hdr.index('PX_STAT_DATE')
            for row in rows:
                n += 1
                if len(row)!=len(hdr): raise ValueError('Invalid row width; no row printed')
                key = row[i].strip()
                if key.upper() in {'','.','NA','N/A','NULL','NAN'}: raise ValueError('Missing episode key')
                dates_by_key[key].append(calendar_ordinal(row[j].strip()))
    assert n==EXPECTED_ROWS and len(dates_by_key)==EXPECTED_KEYS
    dup=eligible=0; hist={task:defaultdict(Counter) for task in ['penultimate','last']}
    for raw_dates in dates_by_key.values():
        dates=sorted(set(raw_dates)); dup+=len(raw_dates)-len(dates)
        if len(dates)<ELIGIBLE_UNIQUE_DATES: continue
        eligible+=1
        for task,idx,future in [('penultimate',len(dates)-2,True),('last',len(dates)-1,False)]:
            for method,doubled in masked_predictions(dates,idx,future).items(): hist[task][method][doubled]+=1
    scores={t:{m:summarize(h) for m,h in v.items()} for t,v in hist.items()}
    assert all(r['n']==eligible for task in scores.values() for r in task.values())
    return {'probe':'reporting_clock_only','python':platform.python_version(),'input_sha256':digest,
            'n_rows':n,'n_keys':len(dates_by_key),'duplicate_key_calendar_date_rows':dup,
            'min_dates':ELIGIBLE_UNIQUE_DATES,'eligible_keys':eligible,'ineligible_keys':len(dates_by_key)-eligible,
            'tolerance_days':TOLERANCE_DAYS,'scores':scores}


def exact_rank(rows):
    a=[list(map(F,r)) for r in rows]; n=len(a[0]); p=0
    assert all(len(r)==n for r in a)
    for j in range(n):
        pivot=next((i for i in range(p,len(a)) if a[i][j]),None)
        if pivot is None: continue
        a[p],a[pivot]=a[pivot],a[p]; v=a[p][j]; a[p]=[x/v for x in a[p]]
        for i in range(len(a)):
            if i!=p and a[i][j]:
                v=a[i][j]; a[i]=[x-v*y for x,y in zip(a[i],a[p])]
        p+=1
    return p


def rank_probe():
    H=[[1,1,0,0],[1,1,1,0],[0,0,0,1]]; null=[1,-1,0,0]
    H_F=[[c*v for c,v in zip(r,[1,F(1,2),1,1])] for r in H]
    ranks={'shared_only':exact_rank(H),'six_visits_identity_dynamics':exact_rank(H*6),
           'duplicate_shared_assay':exact_rank(H+[[1,1,0,0]]),
           'ideal_independent_classical_readout':exact_rank(H+[[1,0,0,0]]),
           'two_visits_known_distinct_kinetics_counterexample':exact_rank(H+H_F)}
    projection=[sum(c*v for c,v in zip(r,null)) for r in H]
    assert projection==[0,0,0] and list(ranks.values())==[3,3,3,4,4]
    epsilons=[F(1),F(1,10),F(1,100)]; sensitivity={}
    for eps in epsilons:
        assert exact_rank(H+[[1,1-eps,0,0]])==4
        sensitivity[str(eps)]=int(2/eps)  # |error in L| <= (error in shared + error in added row)/epsilon
    return {'probe':'exact_algebra_not_clinical_data','python':platform.python_version(),
            'matrix':H,'null_direction':null,'H_times_null':projection,'ranks':ranks,
            'max_L_error_in_units_of_per_assay_absolute_error_bound':sensitivity}


def selfcheck():
    # Clock arithmetic only; these integers are not fabricated clinical records.
    x=[0,10,20,30,40,50]; assert previous_only(x[:4])=={'fixed365':395,'last_gap':40,'median3_gap':40}
    assert masked_predictions(x,4,True)=={'fixed365':710,'last_gap':0,'median3_gap':0,'two_sided_midpoint':0}
    y=x[:-1]+[90]; a=masked_predictions(y,4,True); b=masked_predictions(x,4,True)
    assert all(a[k]==b[k] for k in b if k!='two_sided_midpoint') and a['two_sided_midpoint']!=b['two_sided_midpoint']
    assert summarize(Counter({0:1,2:1}))['median_abs_days']==0.5
    assert summarize(Counter({0:2,60:1,61:1}))['within_30_days_fraction']==.75
    assert calendar_ordinal('3/1/2020')-calendar_ordinal('2/28/2020')==2
    assert exact_rank([[1,1],[1,1]])==1 and exact_rank([[0,0],[0,0]])==0
    rank_probe(); return {'check':'pass','python':platform.python_version()}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='cmd',required=True)
    sub.add_parser('clock').add_argument('zip_path',type=Path); sub.add_parser('rank'); sub.add_parser('check')
    args=parser.parse_args(); selfcheck()
    result=clock(args.zip_path) if args.cmd=='clock' else rank_probe() if args.cmd=='rank' else selfcheck()
    print(json.dumps(result,sort_keys=True,allow_nan=False))
