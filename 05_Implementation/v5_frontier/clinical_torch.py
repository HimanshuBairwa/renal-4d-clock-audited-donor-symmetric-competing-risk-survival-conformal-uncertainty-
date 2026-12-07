import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def full_precision(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def exposure(times, knots):
    return (times[..., None]-knots[:-1]).clamp_min(0).minimum(knots.diff())


def curves(rates, knots, times):
    a = full_precision(rates)
    total = a.sum(dim=2)
    integrated = total*knots.diff()
    start = torch.exp(-torch.cat((torch.zeros_like(total[:, :1]), integrated.cumsum(dim=1)[:, :-1]), dim=1))
    share = a/torch.where(total > 0, total, torch.ones_like(total))[..., None]
    inc = total[:, None, :]*exposure(times, knots)[None, :, :]
    f = torch.einsum("ntb,nbc->ntc", start[:, None, :]*(-torch.expm1(-inc)), share)
    return torch.exp(-inc.sum(dim=2)), f


def hazard_nll(rates, knots, time, cause):
    a = full_precision(rates)
    base = (exposure(time, knots)*a.sum(dim=2)).sum(dim=1)
    bins = (torch.searchsorted(knots, time.contiguous(), right=True)-1).clamp(0, a.shape[1]-1)
    at = a[torch.arange(len(a), device=a.device), bins, (cause-1).clamp_min(0)]
    return base-torch.log(torch.where(cause > 0, at, torch.ones_like(at)))


def spline_cdf(levels, probability, scale, y):
    fraction = ((y[..., None]-levels[..., :-1])/levels.diff(dim=-1)).clamp(0, 1)
    d = (y-levels[..., -1]).clamp_min(0)
    return (fraction*probability.diff()).sum(dim=-1)-(1-probability[-1])*torch.expm1(-d/scale)


def spline_ppf(levels, probability, scale, p):
    fraction = ((p[..., None]-probability[:-1])/probability.diff()).clamp(0, 1)
    q = (fraction*levels.diff(dim=-1)).sum(dim=-1)
    high = torch.maximum(p, probability[-1])
    return q + scale*(torch.log1p(-probability[-1])-torch.log1p(-high))


def spline_crps(levels, probability, scale, y):
    w, dp = levels.diff(dim=-1), probability.diff()
    u = ((y[..., None]-levels[..., :-1])/w).clamp(0., 1.)
    a, z = probability[:-1], probability[:-1]+dp*u
    lo = w*u*(a.square()+a*z+z.square())/3.
    b, c = 1-z, 1-probability[1:]
    hi = w*(1-u)*(b.square()+b*c+c.square())/3.
    d, r = (y-levels[..., -1]).clamp_min(0.), 1-probability[-1]
    return (lo+hi).sum(dim=-1) + d + 2*r*scale*torch.expm1(-d/scale) + .5*r*r*scale + (-y).clamp_min(0)


def pinball(levels, probability, y):
    e = y[..., None]-levels[..., 1:]
    p = probability[1:]
    return torch.maximum(p*e, (p-1)*e).mean(dim=-1)


class RectilinearEncoder(nn.Module):
    def __init__(self, width, hidden, checkpoint_steps):
        super().__init__()
        self.x_gate = nn.Linear(width, 2*hidden)
        self.h_gate = nn.Linear(hidden, 2*hidden, bias=False)
        self.raw_decay = nn.Parameter(torch.zeros(hidden))
        self.checkpoint_steps = checkpoint_steps

    def _advance(self, h, x, gap, alive):
        decay = F.softplus(self.raw_decay)
        xg = self.x_gate(x)
        for i in range(x.shape[1]):
            z = h*torch.exp(-decay*(gap[:, i, None]/365.))
            a, b = (xg[:, i]+self.h_gate(z)).chunk(2, dim=-1)
            u = torch.sigmoid(a)
            v = (1-u)*z+u*torch.tanh(b)
            h = torch.where(alive[:, i, None], v, h)
        return h

    def forward(self, x, gap, alive, age):
        h = x.new_zeros((len(x), self.raw_decay.numel()))
        for j in range(0, x.shape[1], self.checkpoint_steps):
            part = slice(j, j+self.checkpoint_steps)
            args = h, x[:, part], gap[:, part], alive[:, part]
            if self.training and torch.is_grad_enabled():
                h = checkpoint(self._advance, *args, use_reentrant=False)
            else:
                h = self._advance(*args)
        return h*torch.exp(-F.softplus(self.raw_decay)*(age[:, None]/365.))


class JointFlow(nn.Module):
    def __init__(self, width, hidden, checkpoints, knots, base_rates, lab_probability, lab_horizons, sequence):
        super().__init__()
        self.encoder = RectilinearEncoder(width, hidden, checkpoints) if sequence else nn.Sequential(
            nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.state = nn.LayerNorm(hidden)
        self.register_buffer("knots", torch.tensor(knots, dtype=torch.float32))
        self.register_buffer("base_rates", torch.as_tensor(base_rates, dtype=torch.float32).clone())
        self.register_buffer("probability", torch.tensor(lab_probability, dtype=torch.float32))
        self.hazard = nn.Linear(hidden, self.base_rates.numel())
        self.lab_horizons = lab_horizons
        if lab_horizons:
            self.lab = nn.Linear(hidden, lab_horizons*len(lab_probability))

    def forward(self, *inputs):
        h = self.state(self.encoder(*inputs))
        g = full_precision(self.hazard(h)).reshape(len(h), *self.base_rates.shape)
        rate = (F.softplus(g)+1e-5)*self.base_rates
        if not self.lab_horizons:
            return rate, h.new_empty((len(h), 0, len(self.probability))), h.new_empty((len(h), 0))
        values = full_precision(self.lab(h)).reshape(len(h), self.lab_horizons, len(self.probability))
        inc = F.softplus(values[..., :-1]) + 1e-4
        lev = torch.cat((torch.zeros_like(inc[..., :1]), inc.cumsum(dim=-1)), dim=-1)
        return rate, lev, F.softplus(values[..., -1])+1e-4


def joint_loss(model, result, time, cause, labs, lab_weight, pinball_weight):
    r, q, s = (full_precision(v) for v in result)
    with torch.autocast(device_type=r.device.type, enabled=False):
        loss = hazard_nll(r, model.knots, time, cause)
        if model.lab_horizons:
            observed = torch.isfinite(labs)
            y = torch.where(observed, labs, 0.)
            lab = spline_crps(q, model.probability, s, y) + pinball_weight*pinball(q, model.probability, y)
            loss = loss+lab_weight*torch.where(observed, lab, 0.).sum(dim=1)/model.lab_horizons
    return loss
