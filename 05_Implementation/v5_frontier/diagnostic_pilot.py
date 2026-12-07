from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .contracts import Scaler, assert_disjoint
from .protocol import BOOTSTRAPS, DIAG_DAMPING, DIAG_REGULARIZERS, INNER_FOLDS, OUTER_FOLDS, RASHOMON_EPSILON
from .rashomon import GGN, bernoulli_rows, shrinkage


def group_folds(labels, groups, count, seed):
    y = np.asarray(labels)
    g = np.asarray(groups)
    if (y.ndim != 1 or g.shape != y.shape or not np.isin(y, [0, 1]).all() or
            any(v is None or str(v) in {"", "nan"} for v in g) or len(np.unique(g)) < count):
        raise ValueError("explicit recipient grouping and sufficient binary labels required")
    for offset in range(32):
        cv = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed+offset)
        parts = list(cv.split(np.zeros(len(y)), y, g))
        if all(len(np.unique(y[a])) == 2 and len(np.unique(y[b])) == 2 for a, b in parts):
            for a, b in parts:
                assert_disjoint(g, a, b)
                yield a, b
            return
    raise ValueError("cannot construct the requested group-disjoint class-supported folds")


def transform_assay(x, mode, pseudocount):
    raw = np.asarray(x, dtype=float)
    if raw.ndim != 2 or not np.isfinite(raw).all() or (mode != "native" and (raw < 0).any()):
        raise ValueError("expression matrix outside the admitted assay scale")
    if mode == "clr":
        z = np.log(raw+pseudocount)
        return z-z.mean(axis=1, keepdims=True)
    return np.log1p(raw) if mode == "log" else raw


class KernelFit:
    def __init__(self, x, kind, pseudocount):
        self.mode, self.kind = kind.split("_", 1)
        self.pseudocount = pseudocount
        z = transform_assay(x, self.mode, pseudocount)
        self.scaler = Scaler.fit([z])
        self.z = self.scaler.transform(z, mask=False)
        self.crossnorm = np.square(self.z).sum(axis=1)
        base = self.z @ self.z.T
        if self.kind == "shrink":
            rho, mu = shrinkage(base, self.z.shape[1])
            s, u = np.linalg.eigh(base)
            keep = s > max(1e-12, 1e-12*s[-1])
            s, u = s[keep], u[:, keep]
            self.white = (u, 1./np.sqrt(s), np.maximum(rho*mu, 1e-10)+(1-rho)*s/len(base))
            self.right = np.sqrt(s)[:, None]*u.T
            self.wnorm = np.sum(self.right**2/self.white[2][:, None], axis=0)
        if self.kind == "rbf":
            dist = np.maximum(0., self.crossnorm[:, None]+self.crossnorm[None, :]-2*base)
            positive = dist[dist > 1e-10]
            self.gamma = 1/float(np.median(positive)) if len(positive) else 1.
        k = self._cross(self.z)
        s, u = np.linalg.eigh((k + k.T)/2)
        keep = s > max(1e-12, 1e-12*s[-1])
        self.dual = u[:, keep]/np.sqrt(s[keep])
        self.training = k @ self.dual
        if not self.training.shape[1]:
            self.training = np.zeros((len(x), 1))

    def _cross(self, z):
        cross = z @ self.z.T
        if self.kind == "ridge":
            return cross/self.z.shape[1]
        if self.kind == "cosine":
            norm = np.sqrt(np.square(z).sum(axis=1)[:, None]*self.crossnorm[None, :])
            return np.divide(cross, norm, out=np.zeros_like(cross), where=norm > 0.)
        if self.kind == "shrink":
            u, invroot, cov = self.white
            coordinates = (cross @ u)*invroot
            return ((coordinates/cov) @ self.right)/self.z.shape[1]
        if self.kind != "rbf":
            raise ValueError("unknown diagnostic kernel")
        sq = np.square(z).sum(axis=1)[:, None]
        return np.exp(-self.gamma*np.maximum(0., sq+self.crossnorm[None, :]-2*cross))

    def embed(self, x):
        if not self.dual.shape[1]:
            return np.zeros((len(x), 1))
        raw = transform_assay(x, self.mode, self.pseudocount)
        return self._cross(self.scaler.transform(raw, mask=False)) @ self.dual


def _logistic(z, y, c):
    model = LogisticRegression(C=c, solver="lbfgs", max_iter=600, tol=1e-8)
    return model.fit(z, y)


def _paired_auc(y, left, right, groups, seed):
    _, g = np.unique(groups, return_inverse=True)
    blocks = [np.flatnonzero(g == i) for i in range(g.max()+1)]
    rng = np.random.default_rng(seed)
    d = []
    for draw in rng.integers(len(blocks), size=(BOOTSTRAPS, len(blocks))):
        i = np.concatenate([blocks[j] for j in draw])
        if y[i].min() != y[i].max():
            d.append(roc_auc_score(y[i], left[i])-roc_auc_score(y[i], right[i]))
    return [float(v) for v in np.quantile(d, [.025, .975])] if d else None


def interaction_probe(k, model, raw, y):
    xa = transform_assay(raw, k.mode, k.pseudocount)
    diff = np.abs(xa[y == 1].mean(axis=0)-xa[y == 0].mean(axis=0)) / k.scaler.scale
    chosen = np.argsort(-diff, kind="stable")[:min(24, raw.shape[1])]
    reference = np.median(raw, axis=0)
    basis = k.training
    point = model.predict_proba(basis)[:, 1]
    j = np.c_[basis, np.ones(len(basis))]
    gg = GGN(bernoulli_rows(j, point), DIAG_DAMPING)
    pieces = [chosen[i::3] for i in range(3)]
    anchors = []
    for one, two in ((0, 1), (0, 2), (1, 2)):
        a, b, ab = raw.copy(), raw.copy(), raw.copy()
        for dest, cols in ((a, pieces[one]), (b, pieces[two]), (ab, np.r_[pieces[one], pieces[two]])):
            dest[:, cols] = reference[cols]
        anchors.append(np.r_[(basis-k.embed(a)-k.embed(b)+k.embed(ab)).mean(axis=0), 0.])
    gradients = np.stack(anchors)
    support = gg.image(gradients)
    leading = max(0., float(np.linalg.eigvalsh(support)[-1]))
    return float(np.sqrt(2*RASHOMON_EPSILON*leading)), int(np.sum(gg.s > max(1e-12, gg.s[0]*1e-12)))


def nested_diagnosis(data, seed, pseudocount):
    x, y, g = data.x, data.y, data.groups
    mode = "log" if data.counts else "native"
    kinds = [f"{mode}_{k}" for k in ("ridge", "cosine", "rbf", "shrink")]
    if data.counts:
        kinds += ["clr_ridge", "clr_rbf"]
    options = [(k, c) for k in kinds for c in DIAG_REGULARIZERS]
    scores = np.full((len(y), len(options)), np.nan)
    best, ensemble = np.full(len(y), np.nan), np.full(len(y), np.nan)
    winners = Counter()
    fold_aucs, radii, spectral_ranks = [], [], []
    for f, (tr, te) in enumerate(group_folds(y, g, OUTER_FOLDS, seed)):
        inner = np.zeros(len(options))
        for ai, bi in group_folds(y[tr], g[tr], INNER_FOLDS, seed+f+1):
            a, b = tr[ai], tr[bi]
            assert_disjoint(g, a, b, te)
            for i, kind in enumerate(kinds):
                k = KernelFit(x[a], kind, pseudocount)
                z = k.embed(x[b])
                for j, c in enumerate(DIAG_REGULARIZERS):
                    prob = _logistic(k.training, y[a], c).predict_proba(z)[:, 1]
                    inner[i*len(DIAG_REGULARIZERS)+j] += roc_auc_score(y[b], prob)
        ordering = np.argsort(-inner, kind="stable")
        for i, kind in enumerate(kinds):
            k = KernelFit(x[tr], kind, pseudocount)
            z = k.embed(x[te])
            for j, c in enumerate(DIAG_REGULARIZERS):
                model = _logistic(k.training, y[tr], c)
                score = model.predict_proba(z)[:, 1]
                scores[te, i*len(DIAG_REGULARIZERS)+j] = score
                if kind == f"{mode}_rbf" and j == 1:
                    rad, rank = interaction_probe(k, model, x[tr], y[tr])
                    radii.append(rad)
                    spectral_ranks.append(rank)
        best[te] = scores[te, ordering[0]]
        ensemble[te] = scores[np.ix_(te, ordering[:3])].mean(axis=1)
        k, c = options[ordering[0]]
        winners[f"{k}:{c:g}"] += 1
        fold_aucs.append(roc_auc_score(y[te], best[te]))
    if not np.isfinite(scores).all() or not np.isfinite(best).all():
        raise AssertionError("nested CV did not fill every held-out slot exactly once")
    ref = scores[:, 1]
    win = roc_auc_score(y, best)
    baseline = roc_auc_score(y, ref)
    return {"people": int(len(np.unique(g))), "specimens": int(len(y)), "features": int(x.shape[1]), "positive": int(y.sum()),
            "auc_nested": float(win), "auc_ridge_c5": float(baseline), "paired_auc_delta": float(win-baseline),
            "paired_auc_delta_ci95": _paired_auc(y, best, ref, g, seed+240),
            "auc_ensemble": float(roc_auc_score(y, ensemble)), "auc_fold_mean": float(np.mean(fold_aucs)),
            "candidate_auc_descriptive": {f"{k}:{c:g}": float(roc_auc_score(y, scores[:, i])) for i, (k, c) in enumerate(options)},
            "selected_counts": dict(winners), "interaction_joint_semiaxis_mean": float(np.mean(radii)),
            "ggn_jacobian_rank_mean": float(np.mean(spectral_ranks))}
