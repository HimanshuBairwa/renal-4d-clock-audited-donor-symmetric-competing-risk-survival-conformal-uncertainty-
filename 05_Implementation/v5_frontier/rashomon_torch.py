from copy import deepcopy
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .clinical_torch import full_precision


class DeepDiagnostic(nn.Module):
    def __init__(self, features, hidden):
        super().__init__()
        self.first = nn.Linear(features, hidden)
        self.block = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.last = nn.Linear(hidden, 1)

    def forward(self, inputs):
        h = self.first(inputs)
        z = checkpoint(self.block, h, use_reentrant=False) if self.training and torch.is_grad_enabled() else self.block(h)
        return full_precision(self.last(z).squeeze(-1))


def dual_solve(rows, vector, damping):
    gram = rows@rows.T
    gram.diagonal().add_(damping)
    return (vector - rows.T@torch.linalg.solve(gram, rows@vector))/damping


def dual_support(rows, vector, damping, tolerance):
    inv = dual_solve(rows, vector, damping)
    quad = (vector @ inv).clamp_min(0.)
    if tolerance == 0 or float(quad) == 0.:
        return quad*0, torch.zeros_like(vector)
    return torch.sqrt(2*tolerance*quad), inv*torch.sqrt(2*tolerance/quad)


def parameter_vector(result):
    return torch.cat([g.reshape(-1) for g in result])


def empirical_bce(model, x, y):
    with torch.no_grad():
        return float(F.binary_cross_entropy_with_logits(model(x), y))


def sgld(model, x, y, seed, count, step, temperature):
    model.eval()
    generator = torch.Generator(device=x.device).manual_seed(seed)
    for _ in range(count):
        batch = torch.randperm(len(x), device=x.device, generator=generator)[:min(48, len(x))]
        loss = F.binary_cross_entropy_with_logits(model(x[batch]), y[batch])
        grad = torch.autograd.grad(loss, tuple(model.parameters()))
        with torch.no_grad():
            for p, v in zip(model.parameters(), grad):
                noise = torch.randn(p.shape, device=p.device, dtype=p.dtype, generator=generator)
                p.add_(v, alpha=-step).add_(noise, alpha=sqrt(2*step*temperature))
        yield empirical_bce(model, x, y)


def local_interaction_support(model, x, y, damping, tolerance):
    exact = deepcopy(model).double().eval()
    x = x.double()
    parameters = tuple(exact.parameters())
    logits = exact(x)
    p = logits.detach().sigmoid()
    weights = (p*(1-p)/len(p)).sqrt()
    rows = x.new_empty((len(x), sum(w.numel() for w in parameters)))
    for i in range(len(x)):
        row = torch.autograd.grad(logits[i], parameters, retain_graph=(i+1 < len(x)))
        rows[i] = weights[i]*parameter_vector(row)
    delta = (x[y == 1].mean(dim=0)-x[y == 0].mean(dim=0)).abs()
    index = torch.argsort(delta, descending=True, stable=True)[:min(24, x.shape[1])]
    contrasts = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        a, b, ab = x.clone(), x.clone(), x.clone()
        a[:, index[i::3]] = 0.
        b[:, index[j::3]] = 0.
        ab[:, torch.cat((index[i::3], index[j::3]))] = 0.
        functional = (exact(x)-exact(a)-exact(b)+exact(ab)).mean()
        contrasts.append(parameter_vector(torch.autograd.grad(functional, parameters)))
    g = torch.stack(contrasts)
    inv = dual_solve(rows, g.T, damping)
    image = g@inv
    top = torch.linalg.eigvalsh((image+image.T)/2)[-1].clamp_min(0.)
    eigen = torch.linalg.eigvalsh(rows@rows.T).clamp_min(0.)
    rank = torch.count_nonzero(eigen > 1e-11*eigen[-1])
    return float(torch.sqrt(2*tolerance*top)), int(rank)
