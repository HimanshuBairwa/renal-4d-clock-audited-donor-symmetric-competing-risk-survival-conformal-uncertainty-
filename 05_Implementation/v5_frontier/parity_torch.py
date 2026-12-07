from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import clinical, clinical_torch, conformal, conformal_torch, geometry, geometry_torch, rashomon, rashomon_torch
from .contracts import Scaler, history, pack
from .training_torch import fit


def parity(device):
    device = torch.device(device)
    torch.set_num_threads(1)
    torch.manual_seed(1729)
    maxdiff = 0.

    def t(v, dtype=torch.float64):
        return torch.as_tensor(np.asarray(v), dtype=dtype, device=device)

    def check(reference, actual):
        nonlocal maxdiff
        arr = actual.detach().cpu().numpy()
        np.testing.assert_allclose(arr, reference, rtol=1e-6, atol=1e-6, equal_nan=False)
        maxdiff = max(maxdiff, float(np.max(np.abs(arr-reference), initial=0.)))

    r = np.array([[[.12,.04],[.03,.28]], [[.04,.33],[.07,.05]], [[0.,0.],[.17,.09]]])
    k, time, cause = np.array([0., 1., 5.]), np.array([.5, 2., 4.]), np.array([1, 2, 0])
    z = t(r).requires_grad_()
    a, b = clinical.curves(r, k, [0., .9, 1., 5.])
    c, d = clinical_torch.curves(z, t(k), t([0., .9, 1., 5.]))
    check(a, c); check(b, d)
    nll, grad = clinical.hazard_nll(r, k, time, cause)
    v = clinical_torch.hazard_nll(z, t(k), t(time), t(cause, torch.int64))
    check(nll, v)
    check(grad, torch.autograd.grad(v.sum(), z)[0])

    q, p, scale, y = np.array([[0., .9, 2.1, 4.], [0., 1., 4., 8.]]), np.array([0., .25, .6, .92]), np.array([.8, 1.2]), np.array([1.43, 10.4])
    x, s = t(q).requires_grad_(), t(scale).requires_grad_()
    crps, gq, gs = clinical.spline_crps(q, p, scale, y)
    dst = clinical_torch.spline_crps(x, t(p), s, t(y))
    check(crps, dst)
    u, v = torch.autograd.grad(dst.sum(), (x, s))
    check(gq[:, 1:], u[:, 1:]); check(gs, v)
    check(clinical.pinball(q, p, y), clinical_torch.pinball(x, t(p), t(y)))
    cp = clinical.spline_cdf(q, p, scale, y)
    check(cp, clinical_torch.spline_cdf(x, t(p), s, t(y)))
    check(y, clinical_torch.spline_ppf(x, t(p), s, t(cp)))

    p, q = np.array([.3,.22,.48]), np.array([.07,.7,.23])
    field, step = np.array([.3, -.5, 1.2]), .6
    a, b = np.sqrt(p), np.sqrt(q)
    v = geometry_torch.sphere_log(t(a), t(b))
    check(geometry.sphere_log(a,b), v)
    check(b,geometry_torch.sphere_exp(t(a), v))
    check(geometry.fr_action(a,b,step),geometry_torch.fr_action(t(a),t(b),step))
    check(geometry.sqrt_tangent(p, field),geometry_torch.sqrt_tangent(t(p),t(field)))
    f = t(field).requires_grad_()
    predicted = geometry_torch.mirror_step(t(p), f, step)
    check(geometry.mirror_step(p, field, step), predicted)
    g = torch.autograd.grad(predicted[0], f)[0]
    first = geometry.mirror_step(p,field,step)
    check(step*first[0]*(np.array([1.,0.,0.])-first), g)
    j, mobility = np.array([[1., 0.],[-1., 1.],[0., -1.]]), np.array([.3,.2])
    velocity = np.array([.1,.2,-.3])
    for a0, b0 in zip(geometry.graph_action(p, velocity, j, mobility), geometry_torch.graph_action(t(p), t(velocity), t(j), t(mobility))):
        check(a0, b0)

    censor = np.array([[.05,.4], [.07,.02], [.03,0.]])
    bound = np.array([.8, 3., 5.])
    cp = conformal.augmented_failure(r, censor, k, time, cause, bound, 1)
    check(cp, conformal_torch.augmented_failure(t(r),t(censor),t(k),t(time),t(cause,torch.int64),t(bound),1))
    b = np.array([[1.,2.,3.,4.],[1.,2.,3.,4.],[2.,-.4,1.,2.]])
    g = np.array([.5,2.,-.8,.9])
    ra, da = rashomon.GGN(b,.06).support(g,.2)
    rb, db = rashomon_torch.dual_support(t(b),t(g),.06,.2)
    check(ra, rb); check(da, db)
    _architecture_checks(device, t, check)
    _resume_check(device, t, check)
    return maxdiff


def _architecture_checks(device, t, check):
    a = history([[1.], [2.]], [1., 2.], [1.5, 2.], 5.)
    bad = history([[1.], [2.], [80.], [40.]], [1.,2.,3.,7.], [1.5,2.,7.,8.], 5.)
    b = history([[.5], [1.5], [2.7]], [1.,2.,3.], [1.,2.,3.], 5.)
    sc = Scaler.fit([a.x])
    model = clinical_torch.JointFlow(2, 8, 2, [0.,2.,7.], [[.1,.3],[.4,.2]], [0.,.3,.8], 2, True).to(device).double()

    def make(rows):
        x, gap, mask, age = pack(rows, sc)
        return t(x), t(gap), t(mask, torch.bool), t(age)

    model.eval()
    plain = model(*make([a]))
    with_late = model(*make([bad, b]))
    for z, w in zip(plain, with_late):
        check(z.detach().cpu().numpy(), w[:1])
    model.train()
    ret = model(*make([a, b]))
    loss = clinical_torch.joint_loss(model, ret, t([.5,3.]), t([1,0],torch.int64), t([[1., np.nan], [2.,3.]]), .2,.3)
    loss.sum().backward()
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise AssertionError("joint-flow masked loss and backward must stay finite")

    flow = geometry_torch.ConditionalMeanFlow(3, 8, 1e-4).to(device).double()
    p = t([[.3,.2,.5],[.7,.2,.1]])
    y = t([[.2,.2,.6],[.1,.6,.3]])
    l = t([2.,3.])
    loss = geometry_torch.flow_loss(flow,p,p,(p+y)/2,l,y)
    loss.sum().backward()
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in flow.parameters()):
        raise AssertionError("conditional flow backward must stay finite")

    omics = rashomon_torch.DeepDiagnostic(6, 8).to(device).double()
    x = t(np.random.default_rng(19).normal(size=(6,6)))
    y = t([0.,0.,0.,1.,1.,1.])
    sample = list(rashomon_torch.sgld(omics,x,y,23,2,.001,.001))
    radius, rank = rashomon_torch.local_interaction_support(omics,x,y,.04,.02)
    if not (rank > 0 and np.isfinite(radius) and np.isfinite(sample).all()):
        raise AssertionError("deep GGN or SGLD did not produce finite quantities")

    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        compact = deepcopy(model).float()
        values = tuple(m.float() if m.dtype != torch.bool else m for m in make([a,b]))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = compact(*values)
        if any(z.dtype != torch.float32 or not torch.isfinite(z).all() for z in pred):
            raise AssertionError("mixed-precision output must reach the losses in FP32")


def _resume_check(device, t, check):
    model = torch.nn.Linear(3,1).to(device).double()
    other = deepcopy(model)
    x = t(np.random.default_rng(9).normal(size=(9,3)))
    y = t(np.arange(len(x))/10.)

    def make(index):
        idx = torch.as_tensor(index, device=device)
        return x[idx], y[idx]

    def loss(m, q):
        return (m(q[0]).squeeze(-1)-q[1]).square()

    opt = dict(device=device, effective=5, micro=2, lr=.01, decay=.01,bf16=False,seed=23,identity="parity-fixture")
    fit(model,make,loss,len(x),epochs=2,path=None,**opt)
    with TemporaryDirectory(prefix="v5-parity-") as where:
        ck = Path(where)/"test.pt"
        fit(other,make,loss,len(x),epochs=1,path=ck,**opt)
        fit(other,make,loss,len(x),epochs=2,path=ck,**opt)
    check(model(x).detach().cpu().numpy(), other(x))
