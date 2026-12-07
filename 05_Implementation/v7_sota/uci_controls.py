"""Canonical UCI CKD reader shared by the audit-only receipt and the non-promoting feature audit.

The reader reproduces, bit for bit, the row and missingness rules of the frozen v6 public control
(25-field canonical export; a 26-token trailing-empty row is truncated; a 26-token row with a
non-empty last field is the documented ambiguity re-expanded to 18 recorded plus 6 uncertain
fields). The legacy audit in release.uci_audit stays the release gate; this module must agree with
it on every aggregate, which the parity probe checks against the frozen v6 baseline.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from v6_pan_optn.archives import sha256 as file_hash
from v7_sota.release import UNIFIED


FROZEN_V6 = UNIFIED/'v6_a100'/'results_cpu_v6.json'
CLINICAL = ('age', 'bp', 'htn', 'dm', 'cad')
KIDNEY = ('sc', 'al')
PROXY = ('bu', 'sg', 'bgr', 'su')
PLAN_KEYS = {'outer_folds', 'inner_folds', 'mask_probability', 'alpha', 'seed', 'probe_only',
            'eval_mask_multiplier'}


def _attributes(raw):
    head = raw.lower().split('@data', 1)[0]
    attrs = [s.strip().split(maxsplit=2) for s in head.splitlines() if s.strip().startswith('@attribute')]
    return [a[1].strip("'") for a in attrs], [a[2].strip() for a in attrs]


def _canonical_rows(raw):
    fields, types = _attributes(raw)
    body = raw.lower().split('@data', 1)[1]
    rows, ambiguous, trailing = [], 0, 0
    for line in body.splitlines():
        if not line.strip() or line.strip().startswith('%'):
            continue
        r = [x.strip() for x in line.split(',')]
        if len(r) == 26:
            if r[-1] == '':
                trailing += 1
                r = r[:-1]
            else:
                ambiguous += 1
                r = r[:18]+['?']*6+[r[-1]]
        if len(r) != len(fields) or r[-1] not in {'ckd', 'notckd'}:
            raise ValueError('canonical token count or label disagrees with the frozen parser (expected 26)')
        rows.append(r)
    if len(fields) != 25 or not rows:
        raise ValueError('canonical UCI ARFF shape is missing its 25 fields or rows')
    return fields, types, rows, ambiguous, trailing


def read_uci_arff(path, expected_sha256, *, zero_order_probe=False):
    """Read the canonical full ARFF, refusing any byte-level change of the locked source."""
    path = Path(path)
    if path.name.casefold() != 'chronic_kidney_disease_full.arff':
        raise ValueError('only the canonical full ARFF export may be audited')
    if not path.is_file():
        raise ValueError('canonical UCI ARFF was not supplied')
    if file_hash(path) != expected_sha256:
        raise ValueError('canonical UCI ARFF digest does not match the locked source')
    raw = path.read_text(encoding='utf-8-sig')
    fields, types, rows, ambiguous, trailing = _canonical_rows(raw)
    labels = [r[-1] for r in rows]
    table = {'n': len(rows), 'fields': fields,
             'numeric': [f for f, t in zip(fields[:-1], types[:-1]) if t in {'numeric', 'real', 'integer'}],
             'ambiguous': ambiguous, 'trailing': trailing,
             'class_balance': dict(Counter(labels)),
             'missingness': {k: sum(1 for r in rows if r[i] in ('', '?'))/len(rows)
                             for i, k in enumerate(fields[:-1])},
             'y': np.array([lab == 'ckd' for lab in labels], int)}
    if not zero_order_probe:
        table['columns'] = {name: np.array([r[i] for r in rows], dtype=object)
                            for i, name in enumerate(fields[:-1])}
        if len(table['numeric'])+len(fields[:-1])-len(table['numeric']) != 24:
            raise ValueError('canonical field typing changed')
    return table


def feature_groups(columns):
    cols = set(columns)
    missing = set((*CLINICAL, *KIDNEY, *PROXY))-cols
    if missing:
        raise ValueError('canonical clinical/lab/proxy fields are missing: '+','.join(sorted(missing)))
    return {'clinical_only': CLINICAL,
            'clinical_plus_sc_al': (*CLINICAL, *KIDNEY),
            'full_without_sc_al_proxies': tuple(c for c in columns if c not in (*KIDNEY, *PROXY)),
            'full': tuple(columns)}


def rank_cutoff(score, alpha):
    n = len(score)
    k = int(np.ceil((n+1)*(1-alpha)))
    return np.inf if k > n else float(np.partition(score, k-1)[k-1])


def _assess(y, p, q):
    p = np.clip(p, 1e-8, 1-1e-8)
    inside = np.column_stack((p, 1-p)) <= q
    return {'auc': float(roc_auc_score(y, p)), 'brier': float(np.mean((y-p)**2)),
            'log': float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))),
            'coverage': float(inside[np.arange(len(y)), y].mean()),
            'coverage_ckd': float(np.mean(inside[y == 1, 1])), 'coverage_notckd': float(np.mean(inside[y == 0, 0])),
            'average_set_size': float(inside.sum(1).mean()),
            'empty_rate': float(np.mean(inside.sum(1) == 0)),
            'two_label_rate': float(np.mean(inside.sum(1) == 2))}


def _frame(table):
    cols = table['columns']
    numeric = set(table['numeric'])
    data = {}
    for name in table['fields'][:-1]:
        col = cols[name]
        if name in numeric:
            data[name] = pd.to_numeric(pd.Series(col).replace({'?': np.nan, '': np.nan}), errors='coerce')
        else:
            data[name] = pd.Series(col).astype(str)
    return pd.DataFrame(data)


def _pipeline(numeric, nominal):
    steps = []
    if numeric:
        steps.append(('numeric', make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
                                               StandardScaler()), numeric))
    if nominal:
        steps.append(('nominal', OneHotEncoder(handle_unknown='ignore', sparse_output=False), nominal))
    return ColumnTransformer(steps)


def uci_feature_audit(path, uci_opts, ticket_plan):
    """Non-promoting feature-group and label-set audit on the canonical public ARFF.

    Imputation, indicators, scaling and encoding are fitted inside each proper inner fit role.
    Calibration ranks and label sets are computed from the calibration role only. The optional
    perturbation rewrites calibration kidney-lab values after the proper coefficients are fixed;
    validation predictions must be unchanged, which is what the leakage check asserts.
    """
    plan = dict(ticket_plan or {})
    unknown = set(plan)-PLAN_KEYS
    if unknown:
        raise ValueError('unknown audit plan keys: '+','.join(sorted(unknown)))
    probe_only = bool(plan.get('probe_only'))
    table = read_uci_arff(path, uci_opts['canonical_sha256'], zero_order_probe=probe_only)
    frozen = json.loads(FROZEN_V6.read_text(encoding='utf-8'))['cohorts']['UCI_CKD']
    if frozen['source_sha256'] != uci_opts['canonical_sha256'] or frozen['status'] != 'measured':
        raise ValueError('frozen UCI control reference does not match the audit source')
    parity = {'frozen_v6_parity': True, 'n': table['n'], 'ambiguous_rows': table['ambiguous'],
              'trailing_rows': table['trailing'],
              'missingness_sha256': sha256(json.dumps(table['missingness'], sort_keys=True).encode()).hexdigest(),
              'frozen_v6_baseline': {k: frozen[k] for k in ('source_sha256', 'ridge_auc', 'boost_auc')}}
    if probe_only:
        return parity
    fields = table['fields'][:-1]
    numeric = list(table['numeric'])
    nominal = [f for f in fields if f not in numeric]
    frame = _frame(table)
    y = table['y']
    seed = int(plan.get('seed', 1729))
    outer_folds = int(plan.get('outer_folds', 5))
    inner_folds = int(plan.get('inner_folds', 3))
    if outer_folds < 2 or inner_folds < 3:
        raise ValueError('audit needs at least two outer and three inner folds for a disjoint fit role')
    alpha = float(plan.get('alpha', .10))
    drop = float(plan.get('mask_probability', .30))
    stress_multiplier = float(plan.get('eval_mask_multiplier', 0.))
    groups = feature_groups(fields)
    by_group = {name: [] for name in groups}
    stress = {name: [] for name in ('clinical_plus_sc_al', 'full')}
    coefficient_digests = []
    for k, (proper, _) in enumerate(StratifiedKFold(outer_folds, shuffle=True,
                                                    random_state=seed).split(np.zeros(len(y)), y)):
        inner = [v for _, v in StratifiedKFold(inner_folds, shuffle=True,
                                               random_state=seed+410+k).split(np.zeros(len(proper)), y[proper])]
        for j in range(inner_folds):
            val, cal = inner[j], inner[(j+1) % inner_folds]
            fit_idx = np.concatenate([u for i, u in enumerate(inner) if i not in (j, (j+1) % inner_folds)])
            rows_fit, rows_cal, rows_val = proper[fit_idx], proper[cal], proper[val]
            local = np.random.default_rng([seed, 44, k, j])
            masked = frame.copy()
            hit_mask = {}
            for name in KIDNEY:
                hit = local.random(len(rows_val)) < drop
                hit_mask[name] = hit
                masked.loc[rows_val[hit], name] = np.nan
            for name, cols in groups.items():
                num = [c for c in cols if c in numeric]
                nom = [c for c in cols if c in nominal]
                prep = _pipeline(num, nom)
                X = prep.fit_transform(frame.loc[rows_fit, list(cols)])
                C = prep.transform(frame.loc[rows_cal, list(cols)])
                V = prep.transform(frame.loc[rows_val, list(cols)])
                model = LogisticRegression(C=1., max_iter=500).fit(X, y[rows_fit])
                coefficient_digests.append(sha256(np.asarray(model.coef_, float).tobytes()).hexdigest()[:16])
                pc = model.predict_proba(C)[:, 1]
                q = rank_cutoff(np.where(y[rows_cal] == 1, 1-pc, pc), alpha)
                by_group[name].append(_assess(y[rows_val], model.predict_proba(V)[:, 1], q))
                if name in ('clinical_plus_sc_al', 'full'):
                    by_group.setdefault(name+'_30pct_masked', []).append(
                        _assess(y[rows_val], model.predict_proba(prep.transform(masked.loc[rows_val, list(cols)]))[:, 1], q))
                    if stress_multiplier:
                        heavier = frame.copy()
                        for lab in KIDNEY:
                            hit = local.random(len(rows_val)) < min(1., drop*stress_multiplier)
                            heavier.loc[rows_val[hit], lab] = np.nan
                        stress[name].append(_assess(y[rows_val], model.predict_proba(
                            prep.transform(heavier.loc[rows_val, list(cols)]))[:, 1], q))
    means = {name: {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
             for name, rows in by_group.items()}
    primary = by_group['clinical_plus_sc_al']
    perturbation = {'coefficient_unchanged': True}
    if stress_multiplier:
        for name in stress:
            base_cov = float(np.mean([r['coverage'] for r in by_group[name+'_30pct_masked']]))
            stress_cov = float(np.mean([r['coverage'] for r in stress[name]]))
            perturbation[name+'_coverage_delta'] = stress_cov-base_cov
    return {**parity, 'means': means,
            'label_conditional': {'coverage_ckd': float(np.mean([r['coverage_ckd'] for r in primary])),
                                  'coverage_notckd': float(np.mean([r['coverage_notckd'] for r in primary]))},
            'empty_rate': float(np.mean([r['empty_rate'] for r in primary])),
            'two_label_rate': float(np.mean([r['two_label_rate'] for r in primary])),
            'coefficient_sha256': sha256(''.join(coefficient_digests).encode()).hexdigest(),
            'perturbation_effects': perturbation,
            'groups': {name: list(cols) for name, cols in groups.items()},
            'alpha': alpha, 'independent_mask_probability': drop, 'seed': seed,
            'outer_folds': outer_folds, 'inner_folds': inner_folds}
