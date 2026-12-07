"""Additive, destination-conditioned simplex forecasts. No fit or individual loss is persisted."""
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from riemannian_ou import clr_memory, distances, edges, inner_theta, relax, score_block, B, SEED

HALF_LIVES = [365, 90, 30, 14, 7, 4.6, 2.5, 1.5, 1.0]
RATES = np.r_[0., np.log(2.) / np.asarray(HALF_LIVES)]  # per nominal day; exact persistence first
SPLIT_DAYS = 3.
MEMORY = {'CLR_EW7': (7., 1e-10), 'CLR_EW1_5': (1.5, 1e-6)}


def anchors(train):
    """One row per training person at the requested destination day."""
    if not len(train):
        raise ValueError('empty destination')
    root = np.sqrt(train).mean(0)
    return train.mean(0), (root / np.linalg.norm(root))**2


def predict_matched(origin, eu, sph, dt, rate):
    f = -np.expm1(-dt * rate)
    return {'Arith_Euclidean': (1-f)*origin + f*eu,
            'Arith_SphAnchor': (1-f)*origin + f*sph,
            'FR_OU_dual_regime': relax(origin, sph, dt, rate)}


def history_sources(p, who, t):
    out = {k: np.empty_like(p) for k in MEMORY}
    for person in np.unique(who):
        own = np.flatnonzero(who == person)
        own = own[np.argsort(t[own])]
        for j, i in enumerate(own):
            prefix = own[:j+1]
            for name, (half, eps) in MEMORY.items():
                out[name][i] = clr_memory(p[prefix], t[prefix], t[i], half, eps)
    return out


def fold_selection(roots, who, t, ed, outer, memory_roots):
    """Explicit outer exclusion. inner_theta excludes outer AND validation from its root sums.

    Macro weights are recomputed *within* the chosen lag stratum. Absent stratum uses
    the pooled training rate; ties resolve to the first grid entry (slowest rate).
    """
    train_edges = ed[who[ed[:, 0]] != outer]
    if not len(train_edges):
        raise ValueError('no inner transitions')
    dt = t[train_edges[:, 1]] - t[train_edges[:, 0]]
    choices, curves = {}, {}
    for key, subset in [('pooled', train_edges), ('short', train_edges[dt <= SPLIT_DAYS]),
                        ('long', train_edges[dt > SPLIT_DAYS])]:
        if len(subset):
            choices[key], curves[key] = inner_theta(roots, who, t, subset, outer, grid=RATES)
        else:
            choices[key], curves[key] = choices['pooled'], None
    # Joint origin and rate selection, not a post-hoc pick between test-set summaries.
    name, rate, loss = 'LOCF', choices['pooled'], curves['pooled'].min()
    for mem, r in memory_roots.items():
        cand, c = inner_theta(roots, who, t, train_edges, outer, grid=RATES, source_roots=r)
        if c.min() < loss - 1e-13:
            name, rate, loss = mem, cand, c.min()
    choices.update(joint_source=name, joint_rate=rate)
    return choices, curves


def summarize(frame, methods):
    result = score_block(frame, methods)
    if result['persons'] < 2:
        return result
    means = frame.groupby('person', sort=True)[[m+'_'+d for m in methods for d in ('TV','Hellinger')]].mean()
    n = len(means)
    draws = np.random.default_rng(SEED).integers(n, size=(B,n))
    contrasts = [('Pop_Spherical','Pop_Euclidean'), ('Arith_SphAnchor','Arith_Euclidean'),
                 ('FR_OU_dual_regime','Arith_SphAnchor'), ('FR_OU_dual_regime','FR_OU_pooled')]
    result['paired_contrasts'] = {}
    for a, b in contrasts:
        values = {}
        for d in ('TV','Hellinger'):
            v = (means[a+'_'+d] - means[b+'_'+d]).to_numpy()
            values[d] = {'mean_delta':v.mean(), 'ci95':np.quantile(v[draws].mean(1), [.025,.975]).tolist()}
        result['paired_contrasts'][a+' minus '+b] = values
    return result


def forecast(p, who, t, *, include_memory, blocks):
    """Fit per outer person. Blocks are selectors over edge *indices*, never fitted predictors."""
    if (p.ndim != 2 or len(p) != len(who) or len(t) != len(who) or not np.isfinite(t).all()
            or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, rtol=0, atol=1e-9)):
        raise ValueError('invalid aligned time/composition rows')
    ed, adjacent = edges(who, t)
    if len(ed) == 0 or len(np.unique(who[ed[:,0]])) < 3:
        raise ValueError('nested LOPO needs at least three recipients with transitions')
    roots = np.sqrt(p)
    memory = history_sources(p, who, t) if include_memory else {}
    memroot = {k:np.sqrt(v) for k,v in memory.items()}
    rows, counts = [], defaultdict(Counter)
    no_anchor = 0
    for person in np.unique(who[ed[:,0]]):
        choice, curves = fold_selection(roots, who, t, ed, person, memroot)
        for k, v in choice.items():
            if k.startswith('joint') and not include_memory:
                continue
            counts[k][str(v)] += 1
        for k in ['short','long']:
            counts['pooled_fallback_folds'][k] += int(curves[k] is None)
        trained = {}
        for dest in np.unique(t[who != person]):
            trained[dest] = anchors(p[(t == dest) & (who != person)])
        for k in np.flatnonzero(who[ed[:,0]] == person):
            i,j = ed[k]; dt = t[j]-t[i]
            eu, sph = trained.get(t[j], (p[i],p[i]))
            no_anchor += int(t[j] not in trained)
            rate = choice['short' if dt <= SPLIT_DAYS else 'long']
            pred = {'LOCF':p[i], 'Pop_Euclidean':eu, 'Pop_Spherical':sph,
                    'FR_OU_pooled':relax(p[i], sph, dt, choice['pooled']),
                    **predict_matched(p[i], eu, sph, dt, rate)}
            if include_memory:
                pred.update({m:z[i] for m,z in memory.items()})
                origin = pred[choice['joint_source']]
                pred['joint_memory_FR_OU'] = relax(origin, trained[t[j]][1], dt, choice['joint_rate']) if t[j] in trained else origin
            row = {'person':person, 'k':k}
            for m, v in pred.items():
                row[m+'_TV'], row[m+'_Hellinger'] = distances(v, p[j])
            rows.append(row)
    df = pd.DataFrame(rows).set_index('k').sort_index()
    if not np.array_equal(df.index, np.arange(len(ed))):
        raise AssertionError('each edge must have one held-out prediction')
    subsets = {'all_ordered':np.ones(len(ed),bool), 'adjacent':adjacent}
    for label, fn in blocks.items():
        subsets[label] = fn(ed[:,0], ed[:,1])
    return {'outer_people':len(np.unique(who[ed[:,0]])), 'ordered_pairs':len(ed), 'adjacent_pairs':int(adjacent.sum()),
            'pairs_without_training_day_anchor':no_anchor, 'outer_selections':dict(counts),
            'benchmarks':{k:summarize(df.loc[mask],list(pred)) for k,mask in subsets.items()}}


def specification():
    return {'half_lives_days':HALF_LIVES, 'theta_per_day':RATES.tolist(), 'regime_cut_days':SPLIT_DAYS,
            'selection':'All ordered transitions; outer/inner leave-one-recipient-out. Minimize within-regime recipient-macro squared Hellinger; pooled if no inner stratum. First minimum, null first.',
            'anchors':'At destination nominal day, other training recipients only. Euclidean = mean composition; spherical = squared normalized mean root (extrinsic chordal, not intrinsic squared-angle Frechet). Missing day: retain source.',
            'arithmetic':'Both arithmetic predictors use the dual-regime FR-selected rate, not separately tuned; Arith_SphAnchor vs dual FR changes only the interpolation path.',
            'bootstrap':{'resamples':B,'seed':SEED,'interval':'Percentile 95%, paired recipient means; conditional on fitted OOF predictions and observed schedule. Negative loss difference favors first method; marginal, not simultaneous.'}}
