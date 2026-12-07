import torch

from .clinical_torch import exposure


def augmented_failure(rates, censor, knots, time, cause, bound, target):
    h = exposure(bound, knots)
    e = exposure(torch.minimum(bound, time), knots)
    cum = torch.cat((torch.zeros_like(time[:, None]), (censor*knots.diff()).cumsum(dim=1)), dim=1)
    ib = torch.searchsorted(knots, time.contiguous(), right=True)-1
    future = torch.zeros_like(time)
    adjustment = torch.zeros_like(time)
    for b in reversed(range(rates.shape[1])):
        r, g, hb, eb = rates[:, b].sum(dim=1), censor[:, b], h[:, b], e[:, b]
        share = rates[:, b, target-1]/torch.where(r > 0, r, 1.)
        diff = future-share
        observation = (cause > 0) & (time < bound) & (ib == b)
        observed = share+diff*torch.exp(-r*(hb-eb))
        active = observation | (eb > 0)
        cpower = torch.exp(torch.where(active, cum[:, b]+g*eb, 0.))
        adjustment = adjustment + torch.where(observation, ((cause == target).to(time.dtype)-observed)*cpower, 0.)
        rg = r+g
        length = torch.where(rg > 0, -torch.expm1(-rg*eb)/torch.where(rg > 0, rg, 1.), eb)
        adjustment = adjustment + r*diff*torch.exp(-r*(hb-eb))*cpower*length
        future = future*torch.exp(-r*hb)+share*(-torch.expm1(-r*hb))
    return future+adjustment
