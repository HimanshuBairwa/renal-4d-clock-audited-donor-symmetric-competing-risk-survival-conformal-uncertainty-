import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .clinical_torch import full_precision


def sphere_log(a, b):
    cosine = torch.sum(a*b, dim=-1, keepdim=True).clamp(0., 1.)
    tangent = b-cosine*a
    sine = torch.linalg.vector_norm(tangent, dim=-1, keepdim=True)
    angle = torch.atan2(sine, cosine)
    valid = sine > 1e-14
    ratio = angle/torch.where(valid, sine, torch.ones_like(sine))
    return tangent*torch.where(valid, ratio, torch.ones_like(ratio))


def sphere_exp(a, v):
    length = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    return torch.cos(length)*a+torch.sinc(length/torch.pi)*v


def sqrt_tangent(p, field):
    return .5*torch.sqrt(p)*(field-(p*field).sum(dim=-1, keepdim=True))


def mirror_step(p, field, duration):
    return torch.softmax(torch.log(p)+duration*field, dim=-1)


def fr_action(a, b, duration):
    return 4*sphere_log(a, b).square().sum(dim=-1)/duration


def graph_action(p, z, d, m):
    u = torch.linalg.solve((d*m)@d.T+torch.diag(p), z)
    return z@u, m*(d.T@u), p*u, u


class ConditionalMeanFlow(nn.Module):
    def __init__(self, dimension, hidden, interior):
        super().__init__()
        self.interior = interior
        self.first = nn.Linear(3*dimension+3, hidden)
        self.hidden = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.output = nn.Linear(hidden, dimension)

    def inside(self, p):
        return (1-self.interior)*p + self.interior/p.shape[-1]

    def forward(self, p, prev, anchor, lag, start, end):
        x = torch.cat((p.sqrt(), prev.sqrt(), anchor.sqrt(), torch.log1p(lag[:, None])/8., start[:, None], end[:, None]), dim=1)
        h = self.first(x)
        z = checkpoint(self.hidden, h, use_reentrant=False) if self.training and torch.is_grad_enabled() else self.hidden(h)
        field = 3*torch.tanh(full_precision(self.output(z)))+.15*(torch.log(anchor)-torch.log(p))
        return mirror_step(p, field, (end-start)[:, None]), sqrt_tangent(p, field)


def flow_loss(model, origin, prev, anchor, lag, dest):
    p, before, med, y = (model.inside(x) for x in (origin, prev, anchor, dest))
    start, end = torch.zeros_like(lag), torch.ones_like(lag)
    pred, _ = model(p, before, med, lag, start, end)
    mid = torch.full_like(lag, 1./3.)
    psi, target = p.sqrt(), y.sqrt()
    z = sphere_exp(psi, mid[:, None]*sphere_log(psi, target))
    _, v = model(z.square(), before, med, lag, mid, end)
    teacher = sphere_log(z, target)/(end-mid)[:, None]
    half, _ = model(p, before, med, lag, start, mid)
    composed, _ = model(half, before, med, lag, mid, end)
    with torch.autocast(device_type=origin.device.type, enabled=False):
        tv = .5*(pred-dest).abs().sum(dim=1)
        match = (v-teacher).square().sum(dim=1)
        energy = fr_action(psi, pred.sqrt(), lag)
        return tv + .2*match + .02*energy + .05*(pred-composed).abs().sum(dim=1)
