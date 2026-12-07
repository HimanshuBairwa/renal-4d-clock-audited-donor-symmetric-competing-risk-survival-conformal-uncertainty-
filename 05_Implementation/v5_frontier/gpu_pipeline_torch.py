import gc
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from torch.nn import functional as F

from . import clinical_torch, geometry_torch, rashomon_torch
from .artifacts import measured, v4_certificate
from .clinical import curves, spline_cdf, spline_ppf
from .clinical_pilot import (LabFit, RateFit, _clipped_outcome, _dcp_intervals, baseline_regime,
                             censor_survival, lab_metrics, lower_times, survival_metrics)
from .composition_pilot import PairIndex, _anchor, _edge_subset, _inner_cv, _scores, _tv
from .conformal import group_max, split_quantile
from .contracts import Scaler, assert_disjoint, pack, proper_calibration
from .diagnostic_pilot import group_folds, transform_assay
from .parity_torch import parity
from .protocol import (ALPHA, ASSAY_PSEUDOCOUNT, CAL_FRACTION, COMPOSITIONS, COMP_INTERIOR, DIAG_DAMPING,
                       INNER_FOLDS, LAB_PROBS, OUTER_FOLDS, RASHOMON_EPSILON, STAR_KNOTS, UAE_KNOTS)
from .sources import load_composition, load_diagnosis, load_uae
from .star import load_star
from .training_torch import atomic_checkpoint, fit, fold_signature, load_checkpoint

GPU_PROTOCOL = {"epochs": 30, "hidden": 64, "eff": 128, "micro": 32, "lr": .0015,
                "lab_weight": .35, "pinball_weight": .20, "sgld_steps": 4,
                "sgld_eta": .0008, "sgld_temperature": .0001}


def preflight(args):
    root = Path(__file__).resolve().parents[2]
    v4_certificate(root)
    if args.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("no CUDA device is available in this interpreter")
    if torch.cuda.get_device_properties(0).major < 8 or (args.bf16 and not torch.cuda.is_bf16_supported()):
        raise RuntimeError("this suite requires Ampere-or-newer CUDA and native BF16 when requested")
    p = args.checkpoint_dir.resolve()
    if p.is_relative_to(root) or any(s.casefold().startswith("onedrive") for s in p.parts):
        raise ValueError("private checkpoints must be outside the project and OneDrive")
    p.mkdir(parents=True, mode=0o700, exist_ok=True)
    if os.name == "posix" and (p.stat().st_uid != os.getuid() or p.stat().st_mode & 0o077):
        raise PermissionError("checkpoint directory must belong to the user and deny group/other access")
    args.checkpoint_dir = p
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    print(f"Torch FP64 parity (max absolute difference): CPU={parity('cpu'):.3g}; CUDA={parity('cuda'):.3g}", flush=True)


def _release_device():
    gc.collect()
    torch.cuda.empty_cache()


def _schedule(args, decay, seed, epochs):
    return dict(device=torch.device(args.device), epochs=epochs, effective=GPU_PROTOCOL["eff"],
                micro=GPU_PROTOCOL["micro"], lr=GPU_PROTOCOL["lr"],
                decay=decay, bf16=args.bf16, seed=seed)


def _checkpoint(args, name, kind, fold, run, code, source, parts, *, seed, selection):
    settings = {"config": GPU_PROTOCOL, "package": torch.__version__, "torch_cuda": torch.version.cuda,
                "cohort": name, "kind": kind, "fold": fold, "bf16": args.bf16,
                "control_seed": args.seed, "model_seed": seed, "ensemble": args.seeds, "selection": selection}
    digest = fold_signature(code, source, parts, settings)
    return args.checkpoint_dir/f"{name}-{kind}-{fold:03d}-{run:02d}.pt", digest


def _tensor(a, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(a), device=device, dtype=dtype)


def _prediction(net, packer, ix, batch=256):
    parts = None
    with torch.inference_mode():
        for j in range(0, len(ix), batch):
            out = net(*packer(ix[j:j+batch]))
            if parts is None:
                parts = [[] for _ in out]
            for dst, a in zip(parts, out):
                dst.append(a.cpu().numpy())
    return tuple(np.concatenate(a) for a in parts)


def _lab_rows(data, proper, cal, test, fit_cal, fit_test, h, seed):
    x, y = data.x, data.labs[:, h]
    p = np.asarray(LAB_PROBS)
    qc, sc = fit_cal
    qt, st = fit_test
    tr = proper[np.isfinite(y[proper])]
    ac, at = np.isfinite(y[cal]), np.isfinite(y[test])
    yc, yt = y[cal][ac], y[test][at]
    if not len(yt) or len(tr) < INNER_FOLDS:
        return None
    pit = spline_cdf(qc[ac, h], p, sc[ac, h], yc)
    intervals = _dcp_intervals(pit, baseline_regime(x[cal[ac], 0]), baseline_regime(x[test[at], 0]),
                              lambda u: spline_ppf(qt[at, h], p, st[at, h], np.broadcast_to(u, yt.shape)))
    model = LabFit(x[tr], y[tr], data.groups[tr], seed, (1.,), True)
    mu_c = model.predict(x[cal[ac]])[0]
    mu_t = model.predict(x[test[at]])[0]
    baseline = split_quantile(np.abs(yc-mu_c), ALPHA)
    intervals["fixed"] = np.maximum(0, mu_t-baseline), mu_t+baseline
    return yt, intervals, 1.


def _clinical(name, args, code):
    device = torch.device(args.device)
    sequence = name == "STAR"
    data = load_star(args.star_archive, None, args.seed) if sequence else load_uae()
    knots, causes = (STAR_KNOTS, 2) if sequence else (UAE_KNOTS, 1)
    x, t, d, g = data.x, data.time, data.cause, data.groups
    nh = data.labs.shape[1]
    cv = GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=args.seed)
    bounds = {s: np.full(len(t), np.nan) for s in ("raw", "proxy", "aipcw")}
    support = {s: a.copy() for s, a in bounds.items()}
    risk, grisk = np.full(len(t), np.nan), np.full(len(t), np.nan)
    labs = [[] for _ in range(nh)]
    factors = Counter()
    updates = retries = 0
    for f, (dev, te) in enumerate(cv.split(t, groups=g)):
        tr, ca = proper_calibration(g, dev, args.seed+f+90, CAL_FRACTION)
        assert_disjoint(g, tr, ca, te)
        scaler = Scaler.fit(data.histories[i].x for i in tr) if sequence else Scaler.fit([x[tr]])
        censor = RateFit(x[tr], t[tr], d[tr], knots, (0,), .08)
        tt, dd = _clipped_outcome(t, d, knots[-1])
        rate = [(np.count_nonzero(dd[tr] == j)+.5)/max(1., tt[tr].sum()) for j in range(1, causes+1)]
        base = np.tile(rate, (len(knots)-1, 1))

        def packer(index):
            if not sequence:
                return (_tensor(scaler.transform(x[index]), device),)
            a, b, keep, age = pack([data.histories[i] for i in index], scaler)
            return (_tensor(a, device), _tensor(b, device), _tensor(keep, device, torch.bool), _tensor(age, device))

        def make(position):
            idx = tr[position]
            return packer(idx), _tensor(tt[idx], device), _tensor(dd[idx], device, torch.long), _tensor(data.labs[idx], device)

        def loss(model, batch):
            inputs, time, cause, ys = batch
            return clinical_torch.joint_loss(model, model(*inputs), time, cause, ys,
                                            GPU_PROTOCOL["lab_weight"], GPU_PROTOCOL["pinball_weight"])

        aggregate = None
        ii = np.r_[ca, te]
        for j in range(args.seeds):
            seed = args.seed+f*10_000+j*37
            torch.manual_seed(seed)
            net = clinical_torch.JointFlow(len(scaler.center)*2, GPU_PROTOCOL["hidden"], 12, knots,
                                         base, LAB_PROBS, nh, sequence).to(device)
            ck, identity = _checkpoint(args,name,"joint",f,j,code,data.digest,(tr, ca, te),seed=seed,selection="sequence" if sequence else "static")
            status = fit(net, make, loss, len(tr), path=ck, identity=identity,
                         **_schedule(args, .003, seed, GPU_PROTOCOL["epochs"]))
            updates += status["updates"]
            retries += status["shortened_batches"]
            pred = _prediction(net, packer, ii, batch=min(96, status["micro"]))
            if aggregate is None:
                aggregate = [v.astype(float)/args.seeds for v in pred]
            else:
                for dst, v in zip(aggregate, pred):
                    dst += v/args.seeds
            del net, pred
            _release_device()
        r, lev, scale = aggregate
        m = len(ca)
        cc, ct = censor.predict(x[ca])[..., 0], censor.predict(x[te])[..., 0]
        lower, factor = lower_times(r[:m], cc, r[m:], ct, knots, t[ca], d[ca])
        factors[f"factor:{factor:g}"] += 1
        for key, a in lower.items():
            bounds[key][te] = a
            support[key][te] = censor_survival(ct, knots, np.minimum(a, t[te]))
        risk[te] = curves(r[m:], knots, [knots[-1]])[1][:, 0, 0]
        grisk[te] = censor_survival(ct, knots, np.minimum(t[te], knots[-1]))
        for h in range(nh):
            row = _lab_rows(data, tr, ca, te, (lev[:m],scale[:m]), (lev[m:],scale[m:]), h, args.seed+f)
            if row is not None:
                labs[h].append(row)
        del aggregate, lev, scale, r, cc, ct
    out = survival_metrics(t,d,grisk,risk,bounds,support,knots[-1])
    out.update(audit=data.audit, seed_count=args.seeds, outer_folds=OUTER_FOLDS,
               selected_factors=dict(factors), updates=updates, shortened_batches=retries, training_epochs=GPU_PROTOCOL["epochs"])
    if nh:
        out["creatinine"] = {f"day{h}": lab_metrics(values,args.seed+i) for i,(h,values) in enumerate(zip((365,730),labs))}
    return measured(data.digest,out)


def _composition(name, args, code):
    p, g, t, digest, focus = load_composition(name)
    device = torch.device(args.device)
    edge = PairIndex.build(g, t)
    people = np.unique(g[edge.left])
    covers, fixed_covers, tv, persist, envelope, focus_delta = [], [], [], [], [], []
    updates = retries = vacant = 0
    for fold, person in enumerate(people):
        dev = np.flatnonzero(g != person)
        pairs = np.isin(g[dev], people)
        eligible = dev[pairs]
        n = len(np.unique(g[eligible]))
        ncal = max(1,min(n-2,max(9,int(.35*n))))
        tr, ca = proper_calibration(g,eligible,args.seed+fold+100,(ncal+.05)/n)
        tr = np.r_[tr,dev[~pairs]]
        raw_tr = _edge_subset(edge, g, np.unique(g[tr]))
        raw_ca = _edge_subset(edge, g, np.unique(g[ca]))
        raw_te = _edge_subset(edge, g, [person])
        med = _anchor(p,g,t,tr)
        _, diag, scale = _inner_cv(p,g,t,edge,tr)

        def packer(ids):
            left, prev = edge.left[ids], edge.prev[ids]
            x = p[left]
            prev = p[np.where(prev >= 0, prev, left)]
            return (_tensor(x,device),_tensor(prev,device),_tensor(np.broadcast_to(med,x.shape).copy(),device),_tensor(edge.lag[ids],device))

        def make(position):
            idx = raw_tr[position]
            return (*packer(idx),_tensor(p[edge.right[idx]],device))

        def loss(model,batch):
            return geometry_torch.flow_loss(model,*batch)

        index = np.r_[raw_ca,raw_te]
        forecast = np.zeros((len(index),p.shape[1]))
        for j in range(args.seeds):
            seed = args.seed+fold*10_000+j*37
            torch.manual_seed(seed)
            net = geometry_torch.ConditionalMeanFlow(p.shape[1],GPU_PROTOCOL["hidden"],COMP_INTERIOR).to(device)
            ck, identity = _checkpoint(args,name,"meanflow",fold,j,code,digest,(raw_tr,raw_ca,raw_te),seed=seed,selection="fr")
            status = fit(net,make,loss,len(raw_tr),path=ck,identity=identity,
                         **_schedule(args,.003,seed,GPU_PROTOCOL["epochs"]))
            updates += status["updates"]; retries += status["shortened_batches"]
            with torch.inference_mode():
                for i in range(0,len(index),128):
                    a,b,c,l = packer(index[i:i+128])
                    pred,_ = net(net.inside(a),net.inside(b),net.inside(c),l,torch.zeros_like(l),torch.ones_like(l))
                    forecast[i:i+len(l)] += pred.cpu().numpy().astype(float)/args.seeds
            del net, pred, a,b,c,l
            _release_device()
        if (forecast < 0).any() or not np.allclose(forecast.sum(axis=1),1.,atol=1e-6,rtol=0):
            raise FloatingPointError("CUDA mean flow violated compositional conservation")
        forecast /= forecast.sum(axis=1,keepdims=True)
        qc, qt = forecast[:len(raw_ca)], forecast[len(raw_ca):]
        gc0 = g[edge.left[raw_ca]]
        cal,_ = _scores(p,g,edge,raw_ca,qc,diag,scale)
        test,ss = _scores(p,g,edge,raw_te,qt,diag,scale)
        rank = split_quantile(group_max(cal,gc0),ALPHA)
        rt = split_quantile(group_max(_tv(qc,p[edge.right[raw_ca]]),gc0),ALPHA)
        a = _tv(qt,p[edge.right[raw_te]])
        b = _tv(p[edge.left[raw_te]],p[edge.right[raw_te]])
        tv.append(float(a.mean())); persist.append(float(b.mean()))
        covers.append(bool((test <= rank).all())); fixed_covers.append(bool((a <= rt).all()))
        envelope.append(float(np.sin(np.minimum(np.pi/2,rank*ss*np.sqrt(diag.max()))).mean()))
        vacant += int(not np.isfinite(rank))
        if focus is not None:
            keep = (t[edge.left[raw_te]] == focus[0]) & (t[edge.right[raw_te]] == focus[1])
            if keep.any():
                focus_delta.append(float((a-b)[keep].mean()))
    return measured(digest, {"people":len(people),"features":p.shape[1],"pairs":len(edge.left),"seed_count":args.seeds,
                             "outer_folds":len(people),"mean_tv":float(np.mean(tv)),"persistence_tv":float(np.mean(persist)),
                             "directional_coverage":float(np.mean(covers)),"fixed_coverage":float(np.mean(fixed_covers)),
                             "directional_tv_envelope":float(np.mean(envelope)),"full_simplex_folds":vacant,
                             "focus_people":len(focus_delta),"focus_paired_tv_delta":float(np.mean(focus_delta)) if focus_delta else None,
                             "updates":updates,"shortened_batches":retries,"training_epochs":GPU_PROTOCOL["epochs"]})


def _expression_fit(x, ix, mode):
    z = transform_assay(x[ix],mode,ASSAY_PSEUDOCOUNT)
    return Scaler.fit([z])


def _diagnostic_loss(net,batch):
    logit = net(batch[0])
    with torch.autocast(device_type=logit.device.type, enabled=False):
        return F.binary_cross_entropy_with_logits(logit,batch[1],reduction="none")


def _fit_diagnostic(net,z,y,args,seed,epochs,regularizer,ck=None,identity="inner"):
    def make(ix):
        i = torch.as_tensor(ix,device=z.device)
        return z[i],y[i]
    return fit(net,make,_diagnostic_loss,len(y),path=ck,identity=identity,**_schedule(args,regularizer,seed,epochs))


def _diag(name,args,code):
    data = load_diagnosis(name)
    x,y,g = data.x,data.y,data.groups
    device = torch.device(args.device)
    modes = ("log","clr") if data.counts else ("native",)
    options = [(mode,l2) for mode in modes for l2 in (.001,.02)]
    ensemble, bases = np.full(len(y),np.nan),np.full(len(y),np.nan)
    accepted = trials = updates = retries = 0
    support, ranks = [], []
    for f,(tr,te) in enumerate(group_folds(y,g,OUTER_FOLDS,args.seed)):
        inner = np.zeros(len(options))
        for j,(a,b) in enumerate(group_folds(y[tr],g[tr],INNER_FOLDS,args.seed+f+1)):
            a,b = tr[a],tr[b]
            assert_disjoint(g,a,b,te)
            for k,(mode,reg) in enumerate(options):
                scale = _expression_fit(x,a,mode)
                za = _tensor(scale.transform(transform_assay(x[a],mode,ASSAY_PSEUDOCOUNT),mask=False),device)
                zb = _tensor(scale.transform(transform_assay(x[b],mode,ASSAY_PSEUDOCOUNT),mask=False),device)
                seed = args.seed+f*503+j*17
                torch.manual_seed(seed)
                net = rashomon_torch.DeepDiagnostic(x.shape[1],GPU_PROTOCOL["hidden"]).to(device)
                _fit_diagnostic(net,za,_tensor(y[a],device),args,seed,max(6,GPU_PROTOCOL["epochs"]//4),reg)
                inner[k] += rashomon_torch.empirical_bce(net,zb,_tensor(y[b],device))
                del net,za,zb
                _release_device()
        mode,reg = options[int(np.argmin(inner))]
        scale = _expression_fit(x,tr,mode)
        z = _tensor(scale.transform(transform_assay(x[tr],mode,ASSAY_PSEUDOCOUNT),mask=False),device)
        yy = _tensor(y[tr],device)
        models = []
        for j in range(args.seeds):
            seed = args.seed+f*10_000+j*61
            torch.manual_seed(seed)
            net = rashomon_torch.DeepDiagnostic(x.shape[1],GPU_PROTOCOL["hidden"]).to(device)
            ck, identity = _checkpoint(args,name,"deep",f,j,code,data.digest,(tr,te),seed=seed,selection=(mode,reg))
            status = _fit_diagnostic(net,z,yy,args,seed,GPU_PROTOCOL["epochs"],reg,ck,identity)
            updates += status["updates"]; retries += status["shortened_batches"]
            models.append((ck,identity,rashomon_torch.empirical_bce(net,z,yy),True))
            for q in range(2):
                path = ck.with_name(f"{ck.stem}-proposal{q}.pt")
                sig = identity+f":{q}"
                if path.is_file():
                    state = load_checkpoint(path,sig)
                    net.load_state_dict(state["model"])
                    score = rashomon_torch.empirical_bce(net,z,yy)
                    del state
                else:
                    score = list(rashomon_torch.sgld(net,z,yy,seed+q+1,GPU_PROTOCOL["sgld_steps"],
                                                     GPU_PROTOCOL["sgld_eta"],GPU_PROTOCOL["sgld_temperature"]))[-1]
                    atomic_checkpoint(path,{"identity":sig,"model":net.state_dict()})
                models.append((path,sig,score,False))
            del net
            _release_device()
        best = min(models,key=lambda v:v[2])
        eligible = [row for row in models if row[2] <= best[2]+RASHOMON_EPSILON]
        accepted += sum(not row[3] for row in eligible)
        trials += 2*args.seeds
        zz = _tensor(scale.transform(transform_assay(x[te],mode,ASSAY_PSEUDOCOUNT),mask=False),device)
        net = rashomon_torch.DeepDiagnostic(x.shape[1],GPU_PROTOCOL["hidden"]).to(device).eval()
        selected_predictions, baseline_predictions = [], []
        allowed = {row[0] for row in eligible}
        for path,signature,_,is_seed in models:
            if is_seed or path in allowed:
                state = load_checkpoint(path,signature)
                net.load_state_dict(state["model"])
                del state
                with torch.inference_mode():
                    prob = net(zz).sigmoid().cpu().numpy()
                if is_seed:
                    baseline_predictions.append(prob)
                if path in allowed:
                    selected_predictions.append(prob)
        ensemble[te] = np.mean(selected_predictions,axis=0)
        bases[te] = np.mean(baseline_predictions,axis=0)
        net.load_state_dict(load_checkpoint(best[0],best[1])["model"])
        radius,rank = rashomon_torch.local_interaction_support(net,z,yy,DIAG_DAMPING,RASHOMON_EPSILON)
        support.append(radius); ranks.append(rank)
        del net,z,zz,yy
        _release_device()
    if not np.isfinite(ensemble).all() or not np.isfinite(bases).all():
        raise FloatingPointError("held-out deep ensemble scores are incomplete")
    prob = np.clip(ensemble,1e-12,1-1e-12)
    return measured(data.digest,{"people":len(np.unique(g)),"specimens":len(y),"features":x.shape[1],"positive":int(y.sum()),
                                 "seed_count":args.seeds,"outer_folds":OUTER_FOLDS,"training_epochs":GPU_PROTOCOL["epochs"],
                                 "ensemble_auc":float(roc_auc_score(y,ensemble)),"prior_auc":float(roc_auc_score(y,bases)),
                                 "heldout_bce":float(np.mean(-y*np.log(prob)-(1-y)*np.log1p(-prob))),
                                 "sample_acceptance":accepted/trials,"selected_count":accepted,
                                 "ggn_support_mean":float(np.mean(support)),"ggn_rank_mean":float(np.mean(ranks)),
                                 "updates":updates,"shortened_batches":retries})


def gpu_cohort(name,args,code):
    torch.cuda.reset_peak_memory_stats()
    if name in {"STAR","UAE"}:
        result = _clinical(name,args,code)
    elif name in COMPOSITIONS:
        result = _composition(name,args,code)
    else:
        result = _diag(name,args,code)
    result["metrics"]["cuda_peak_mib"] = float(torch.cuda.max_memory_allocated()/2**20)
    _release_device()
    return result
