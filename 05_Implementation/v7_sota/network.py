from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.interpolate import BSpline
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as rematerialize


def dependence(x, y, hx, hy, block):
    n = len(x)
    if x.ndim != 2 or y.ndim != 2 or len(y) != n or min(hx, hy) <= 0 or block < 1:
        raise ValueError('dependence requires an aligned effective batch and positive bandwidths')
    if n < 2:
        zero = (x.sum() + y.sum()) * 0.
        return zero, zero
    split = list(zip(x.split(block), y.split(block)))

    def matrices(xi, yi, xj, yj):
        d = torch.cdist(xi, xj, compute_mode='donot_use_mm_for_euclid_dist')
        e = torch.cdist(yi, yj, compute_mode='donot_use_mm_for_euclid_dist')
        return torch.stack((torch.exp(-.5*(d/hx).square()), torch.exp(-.5*(e/hy).square()), d, e))

    with torch.no_grad():
        means = [sum(matrices(xi, yi, xj, yj).sum(2) for xj, yj in split)/n for xi, yi in split]
        grand = torch.cat(means, dim=1).mean(1)[:, None, None]

    def tile(xi, yi, xj, yj, mi, mj):
        # Gradients against a doubly centered matrix are centered, so the derivatives of the means vanish.
        k, l, d, e = matrices(xi, yi, xj, yj) - mi[:, :, None] - mj[:, None, :] + grand
        return torch.stack(((k*l).sum(), (d*e).sum(), d.square().sum(), e.square().sum()))

    evaluate = rematerialize if torch.is_grad_enabled() and (x.requires_grad or y.requires_grad) else None
    total = x.new_zeros(4)
    for (xi, yi), mi in zip(split, means):
        for (xj, yj), mj in zip(split, means):
            args = (xi, yi, xj, yj, mi, mj)
            total = total + (evaluate(tile, *args, use_reentrant=False, preserve_rng_state=False) if evaluate else tile(*args))
    hsic, de, dd, ee = total.unbind()
    nonzero = (dd > 0) & (ee > 0)
    denom = torch.where(nonzero, dd*ee, 1.).sqrt()
    return hsic/(n-1)**2, torch.where(nonzero, de/denom, 0.)


def pair_log_odds(a, b, j, k):
    d = a-b
    if isinstance(j, int):
        return d[..., j]-d[..., k]
    return d.gather(-1, j[..., None]).squeeze(-1) - d.gather(-1, k[..., None]).squeeze(-1)


def _daily_normalizer(causes):
    valid = torch.isfinite(causes).any(-1, keepdim=True)
    safe = torch.where(valid, causes, 0.)
    odds = torch.logsumexp(safe, dim=-1)
    return torch.where(valid.squeeze(-1), torch.logaddexp(torch.zeros_like(odds), odds), 0.), safe


def _cif_inputs(logits, duration):
    # Keep FP64 probes in double; never let a BF16/FP16 input accumulate log survival at low precision.
    dtype = torch.float64 if torch.float64 in (logits.dtype, duration.dtype) else torch.float32
    total, safe = _daily_normalizer(logits[..., 1:].to(dtype))
    return -total * duration.to(dtype), safe


def _incidence(lp, safe):
    # Exclusive triangular accumulation on the short, locked time grid. A masked reduction
    # implements the triangular product without floating CUDA cumsum, TF32 or autocast GEMM.
    bins = torch.arange(lp.shape[-1], device=lp.device)
    before = torch.where(bins[:, None] > bins[None, :], lp[..., None, :], 0.).sum(-1)
    return ((before.exp() * -torch.expm1(lp))[..., None] * safe.softmax(-1)).sum(-2)


def torch_cif(logits, duration):
    with torch.autocast(logits.device.type, enabled=False):
        return _incidence(*_cif_inputs(logits, duration))


def torch_horizon_probabilities(logits, duration):
    with torch.autocast(logits.device.type, enabled=False):
        lp, safe = _cif_inputs(logits, duration)
        return torch.cat((lp.sum(-1).exp()[..., None], _incidence(lp, safe)), dim=-1)


def spline_basis(days, breaks):
    """Clamped cubic basis at elapsed days; no extrapolation beyond the locked horizon."""
    t, k = np.asarray(days, float), np.asarray(breaks, float)
    if (t.ndim != 1 or k.ndim != 1 or len(k) < 2 or k[0] != 0. or not np.all(np.diff(k) > 0.)
            or not np.isfinite(k).all() or not np.all(np.isfinite(t) & (t >= 0.) & (t <= k[-1]))):
        raise ValueError('invalid elapsed days or spline phase boundaries')
    knots = np.r_[np.repeat(k[0], 3), k, np.repeat(k[-1], 3)]
    return BSpline(knots, np.eye(len(knots)-4), 3, extrapolate=False)(t)


def _daily_logits_from_log_rates(log_rates, valid):
    active = torch.where(valid, log_rates, -torch.inf)
    total = torch.where(valid, log_rates, -torch.inf).exp().sum(-1, keepdim=True)
    safe = torch.where(total > 0., total, 1.)
    # log(p_c/p_0) for constant rates over one day, evaluated without exp(total).
    correction = total + (-torch.expm1(-safe)/safe).log()
    return F.pad(active + torch.where(total > 0., correction, 0.), (1, 0))


def _time_basis_matrix(bins, rank, dtype=torch.float32, device='cpu'):
    if rank <= 1 or bins <= 1:
        return torch.ones((bins, 1), dtype=dtype, device=device)
    cols = [torch.ones(bins, dtype=dtype, device=device)]
    t_lin = torch.linspace(-1., 1., bins, dtype=dtype, device=device)
    cols.append(t_lin)
    if rank >= 3:
        early = torch.exp(-torch.arange(bins, dtype=dtype, device=device) / 1.5)
        early = (early - early.mean()) / early.std().clamp_min(1e-6)
        cols.append(early)
    for k in range(3, rank):
        wave = torch.cos(torch.pi * (k - 1) * torch.linspace(0., 1., bins, dtype=dtype, device=device))
        cols.append((wave - wave.mean()) / wave.std().clamp_min(1e-6))
    return torch.stack(cols[:rank], dim=-1)


def _smooth_clip(x, bound=3.):
    return x * torch.rsqrt(1. + (x / bound).square())


def _path_summary(x, t, present):
    """Continuous-path 4D pre-index statistics: observational intensity, decayed integral,
    total variation, and depth-2 lead-lag log-signature area on primary channels."""
    w = x.shape[-1]
    if w == 0:
        return x.new_zeros((len(x), 1))
    has_mask = (w % 2 == 0)
    half = w // 2 if has_mask else w
    lead_dim = min(4, half)
    n_pairs = lead_dim * (lead_dim - 1) // 2
    out_dim = 3 * half + 1 + n_pairs
    if t.shape[1] == 0:
        return x.new_zeros((len(x), out_dim))
    live = present & torch.isfinite(t) & (t < 0)
    if has_mask:
        value, missing = x.chunk(2, dim=-1)
        live = live & ((~missing.bool()) & torch.isfinite(value)).any(-1)
    else:
        live = live & torch.isfinite(x).any(-1)
    order = torch.argsort(torch.where(live,t,torch.inf),dim=1,stable=True)
    live, t = live.gather(1,order),t.gather(1,order)
    x = x.gather(1,order[...,None].expand_as(x))
    elapsed = torch.where(live, -t / 365., 0.)
    if has_mask:
        val, miss = x.chunk(2, dim=-1)
        ok = live[..., None] & (~miss.bool()) & torch.isfinite(val)
    else:
        val = x
        ok = live[..., None] & torch.isfinite(val)
    v = _smooth_clip(torch.where(ok, val, 0.), 4.)
    decay_w = torch.where(ok, torch.exp(-elapsed[..., None] / 1.5), 0.)
    integral = (v * decay_w).sum(1) / decay_w.sum(1).clamp_min(1.)
    intensity = torch.log1p(ok.to(x.dtype).sum(1))
    total_obs = torch.log1p(live.to(x.dtype).sum(1, keepdim=True))
    if t.shape[1] > 1:
        both = ok[:, 1:] & ok[:, :-1]
        dv = torch.where(both, (v[:, 1:] - v[:, :-1]).abs(), 0.).sum(1)
        variation = torch.log1p(dv)
    else:
        variation = torch.zeros_like(integral)
    parts = [intensity, integral, variation, total_obs]
    if n_pairs > 0:
        if t.shape[1] > 1:
            vl = v[..., :lead_dim]
            okl = ok[..., :lead_dim]
            # Cumulative path from start for discrete Lévy area sum_{s<u} (v_i(s) dv_j(u) - v_j(s) dv_i(u))/2
            dv_step = torch.where(okl[:, 1:] & okl[:, :-1], vl[:, 1:] - vl[:, :-1], 0.)
            prev_v = vl[:, :-1]
            areas = []
            for a in range(lead_dim):
                for b in range(a + 1, lead_dim):
                    area = .5 * (prev_v[..., a] * dv_step[..., b] - prev_v[..., b] * dv_step[..., a]).sum(1)
                    areas.append(_smooth_clip(area, 3.))
            parts.append(torch.stack(areas, dim=-1))
        else:
            parts.append(x.new_zeros((len(x), n_pairs)))
    return torch.cat(parts, dim=-1)


class DualClock(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.rate = nn.Parameter(torch.zeros(hidden))
        self.cell = nn.GRUCell(width+2, hidden)
        self.attn = nn.Linear(hidden, 1)
        half = width // 2 if width % 2 == 0 else width
        lead_dim = min(4, half)
        path_dim = (3 * half + 1 + lead_dim * (lead_dim - 1) // 2) if half else 1
        self.path_proj = nn.Linear(path_dim, hidden, bias=False)
        nn.init.zeros_(self.path_proj.weight)

    def forward(self, base, x, t, present):
        if x.shape[1] == 0:
            return torch.zeros_like(base)
        h = torch.zeros_like(base)
        last = torch.zeros_like(t[:, 0])
        counts = torch.zeros_like(last)
        decay = F.softplus(self.rate)
        states, seen = [], []
        for j in range(x.shape[1]):
            ok = present[:, j] & (t[:, j] < 0) & torch.isfinite(t[:, j])
            day = torch.where(ok, t[:, j], last)
            gap = torch.where(counts>0, (day-last).clamp_min(0), 0.)/365.
            decayed = h * torch.exp(-gap[:, None]*decay)
            counts = counts + ok
            values = torch.where(ok[:, None], x[:, j], 0.)
            features = torch.cat((values, gap[:, None], torch.log1p(counts)[:, None]), dim=1)
            h = torch.where(ok[:, None], self.cell(features, decayed), h)
            last = day
            states.append(h*torch.exp(day[:, None]*decay/365.))
            seen.append(ok)
        state, mask = torch.stack(states, 1), torch.stack(seen, 1)
        logits = self.attn(state).squeeze(-1).masked_fill(~mask, -torch.inf)
        logits = torch.where(mask.any(1, keepdim=True), logits, 0.)
        weight = torch.where(mask, logits.softmax(1), 0.)
        any_live = mask.any(1, keepdim=True)
        path_term = torch.where(any_live, self.path_proj(_path_summary(x, t, present)), 0.)
        return (state*weight[..., None]).sum(1) + path_term


class DecayedAttention(nn.Module):
    def __init__(self,width,hidden):
        super().__init__()
        self.rate = nn.Parameter(torch.zeros(hidden))
        self.embed = nn.Linear(width+1,hidden)
        self.query = nn.Linear(hidden,hidden)
        half = width // 2 if width % 2 == 0 else width
        self.slope = nn.Linear(half,hidden,bias=False)
        lead_dim = min(4, half)
        path_dim = (3 * half + 1 + lead_dim * (lead_dim - 1) // 2) if half else 1
        self.path_proj = nn.Linear(path_dim, hidden, bias=False)
        nn.init.zeros_(self.path_proj.weight)

    def forward(self,base,x,t,present):
        if t.shape[1]==0:
            return torch.zeros_like(base)
        live = present & torch.isfinite(t) & (t<0)
        elapsed = torch.where(live,-t/365.,0.)
        token = torch.cat((torch.where(live[...,None],x,0.),elapsed.log1p()[...,None]),dim=-1)
        z = self.embed(token).tanh()*torch.exp(-elapsed[...,None]*F.softplus(self.rate))
        score = (z*self.query(base)[:,None]).sum(-1)/z.shape[-1]**.5
        score = score.masked_fill(~live,-torch.inf)
        score = torch.where(live.any(1,keepdim=True),score,0.)
        pooled = (z*torch.where(live,score.softmax(1),0.)[...,None]).sum(1)
        value,missing = x.chunk(2,dim=-1) if x.shape[-1]%2==0 else (x, torch.zeros_like(x))
        ok = live[...,None]&~missing.bool()
        n = ok.sum(1).clamp_min(1)
        time = -elapsed[...,None]
        center = (time*ok).sum(1)/n
        dx = torch.where(ok,time-center[:,None],0.)
        dd = dx.square().sum(1)
        slope = torch.where(dd>0,(dx*torch.where(ok,value,0.)).sum(1)/dd.clamp_min(1e-8),0.)
        any_live = live.any(1, keepdim=True)
        path_term = torch.where(any_live, self.path_proj(_path_summary(x, t, present)), 0.)
        return pooled+self.slope(slope.clamp(-6.,6.))+path_term


class AdditivePLE(nn.Module):
    def __init__(self,knots,outputs):
        super().__init__()
        self.register_buffer('knots',knots)
        shape = (*knots.shape[:-1],knots.shape[-1]-1,outputs)
        self.projection = nn.Parameter(knots.new_zeros(shape))

    def basis(self, x, task):
        knots = self.knots[task]
        low = knots[...,:-1]
        width = knots[...,1:]-low
        z = ((x[...,None]-low)/width.clamp_min(1e-6)).clamp(0.,1.)
        return torch.where(width>1e-6,z,0.)

    def forward(self,x,task):
        return torch.einsum('nfk,nfko->no',self.basis(x,task),self.projection[task])


class PeriodicNumeric(nn.Module):
    def __init__(self, width, hidden, frequencies, std, smooth_clip=False):
        super().__init__()
        self.has_mask = (width % 2 == 0)
        fields = width // 2 if self.has_mask else width
        self.smooth_clip = smooth_clip
        self.scale = nn.Parameter(torch.ones(fields))
        self.frequency = nn.Parameter(torch.empty(fields,frequencies).normal_(0.,std))
        self.phase_bias = nn.Parameter(torch.empty(fields,frequencies).uniform_(-torch.pi, torch.pi))
        self.missing = nn.Parameter(torch.zeros(fields,2*frequencies))
        in_dim = (2*fields if self.has_mask else fields) + 2*fields*frequencies
        self.proj = nn.Linear(in_dim,hidden)

    def forward(self,x):
        if self.has_mask:
            value,mask = x.chunk(2,dim=-1)
            missing = mask.bool()
            value = torch.where(missing,0.,value)
        else:
            value = x
            missing = ~torch.isfinite(value)
            value = torch.where(missing,0.,value)
            mask = None
        if self.smooth_clip:
            value = _smooth_clip(value, 3.)
        scaled = value * self.scale
        phase = (2.*torch.pi)*scaled[...,None]*self.frequency + self.phase_bias
        wave = torch.cat((phase.cos(),phase.sin()),dim=-1)
        wave = torch.where(missing[...,None],self.missing,wave)
        parts = (scaled,mask,wave.flatten(-2)) if mask is not None else (scaled,wave.flatten(-2))
        return self.proj(torch.cat(parts,dim=-1))


class GatedResidual(nn.Module):
    def __init__(self,hidden,members=1):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.expand = nn.Linear(hidden,2*hidden)
        self.contract = nn.Linear(hidden,hidden)
        self.members = members
        if members > 1:
            # TabM deterministic BatchEnsemble adapters: initialized at 1 so step-0 matches single-member trunk, free to diversify!
            self.r_adapter = nn.Parameter(torch.ones(members, hidden))
            self.s_adapter = nn.Parameter(torch.ones(members, hidden))

    def forward(self,x):
        # x can be (B, H) or (B, M, H)
        z = self.norm(x)
        if self.members > 1 and z.ndim == 3:
            z = z * self.r_adapter[None]
        gate,value = self.expand(z).chunk(2,dim=-1)
        out = self.contract(F.silu(gate)*value)
        if self.members > 1 and out.ndim == 3:
            out = out * self.s_adapter[None]
        return x+out


def _stem(width,hidden,architecture):
    smooth = bool(architecture.get('smooth_clip'))
    if architecture['kind']=='linear':
        if smooth:
            return nn.Sequential(PeriodicNumeric(width, hidden, 2, .10, smooth_clip=True), nn.SiLU())
        return nn.Sequential(nn.Linear(width,hidden),nn.Tanh())
    return PeriodicNumeric(width,hidden,architecture['frequencies'],architecture['frequency_std'],smooth_clip=smooth)


class FamilyResidual(nn.Module):
    def __init__(self,widths,hidden,architecture):
        super().__init__()
        self.widths = widths
        self.stems = nn.ModuleDict({str(i):_stem(w,hidden,architecture) for i,w in enumerate(widths) if w})

    def forward(self,base,task,x):
        if not self.stems or x is None:
            return base
        delta = torch.zeros_like(base)
        for key,stem in self.stems.items():
            i = int(key)
            rows = torch.nonzero(task==i,as_tuple=True)[0]
            if len(rows):
                delta.index_copy_(0,rows,stem(x[rows,:self.widths[i]]).to(base.dtype))
        return base+delta


def _readout(head,latents,dtype):
    terms = [F.linear(z,w).to(dtype) for z,w in zip(latents,head.weight.chunk(len(latents),dim=1))]
    bias = head.bias.to(dtype).expand_as(terms[0])
    parts = torch.stack((*terms,bias),dim=1)
    return parts.sum(1),parts


class OrganNet(nn.Module):
    def __init__(self, static_widths, history_width, n_tasks, hidden, bins, active_causes, sigma_floor, *, architecture, family_widths):
        super().__init__()
        self.bins = bins
        self.n_causes = max(active_causes)
        self.sigma_floor = sigma_floor
        self.register_buffer('active', torch.as_tensor(active_causes))
        kind = architecture['kind']
        if kind not in ('linear','periodic') or len(family_widths)!=n_tasks:
            raise ValueError('invalid model architecture or task feature widths')
        self.heads = architecture['attention_heads'] if kind=='periodic' else 1
        if hidden%self.heads:
            raise ValueError('attention heads must divide the latent width')
        self.wide = bool(architecture.get('wide'))
        self.rezero = bool(architecture.get('rezero'))
        self.members = int(architecture.get('members',1)) if self.rezero else 1
        self.spline_knots = architecture.get('spline_knots')
        self.head_bins = bins
        if self.spline_knots is None:
            self.time_basis_rank = max(1, min(bins, int(architecture.get('time_basis', 1))))
            basis = _time_basis_matrix(bins, self.time_basis_rank)
        else:
            edges = np.asarray(architecture['spline_bin_edges'], float)
            if len(edges) != bins+1 or not np.all(np.diff(edges)>0.) or not set(self.spline_knots)<=set(edges):
                raise ValueError('spline phases must align with the locked observation grid')
            basis = torch.from_numpy(spline_basis((edges[1:]+edges[:-1])/2., self.spline_knots))
            self.time_basis_rank = self.head_bins = basis.shape[1]
        self.register_buffer('time_basis', basis)
        self.static = nn.ModuleList([_stem(w,hidden,architecture) for w in static_widths])
        self.residual = nn.ModuleList([FamilyResidual(w,hidden,architecture) for w in zip(*family_widths)])
        depth = architecture.get('depth', 2)
        # Keep donor tower deterministic across members (members=1) so donor_i == donor_j holds strictly; diversify recipient & compat!
        self.gates = nn.ModuleList([
            nn.Sequential(*(GatedResidual(hidden, members=1 if idx==0 else self.members) for _ in range(depth)))
            if kind=='periodic' else nn.Identity() for idx in range(len(static_widths))
        ])
        self.history = (DecayedAttention if architecture.get('history')=='attention' else DualClock)(history_width,hidden)
        self.query = nn.Linear(2*hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.adapter_d = nn.Embedding(n_tasks, hidden)
        self.adapter_r = nn.Embedding(n_tasks, hidden)
        self.adapter_c = nn.Embedding(n_tasks, hidden)
        h_out = self.head_bins*self.n_causes
        self.logit_d = nn.Linear(hidden, 1 if self.spline_knots is not None else h_out, bias=False)
        self.logit_r = nn.Linear(hidden, h_out, bias=False)
        self.logit_c = nn.Linear(hidden, h_out, bias=False)
        self.time_bias = nn.Embedding(n_tasks, h_out)
        nn.init.zeros_(self.time_bias.weight)
        self.log_quantiles = bool(architecture.get('log_quantiles'))
        self.lab = nn.Linear(3*hidden,6 if self.log_quantiles else 4)
        if self.log_quantiles:
            self.lab_task = nn.Embedding(n_tasks,6)
            # Small finite random init on lab correction head when gated so ReZero lab gate receives nonzero gradient!
            if self.wide and self.rezero:
                nn.init.normal_(self.lab.weight, 0., .02)
            else:
                nn.init.zeros_(self.lab.weight)
            nn.init.zeros_(self.lab.bias)
            nn.init.zeros_(self.lab_task.weight)
        self.binary = nn.Linear(3*hidden, 2)
        self.uncertainty = nn.Embedding(n_tasks,3) if architecture.get('uncertainty') else None
        if self.uncertainty is not None:
            nn.init.zeros_(self.uncertainty.weight)
        self.ple = nn.ModuleList()
        self.ple_lab = nn.ModuleList()
        if self.wide:
            widths = [a+max(v[i] for v in family_widths) for i,a in enumerate(static_widths)]
            if self.time_basis_rank == 1:
                self.wide_coeff = nn.ParameterList(nn.Parameter(torch.zeros(n_tasks,w,self.n_causes)) for w in widths)
            else:
                self.wide_coeff = nn.ParameterList(
                    nn.Parameter(torch.zeros(n_tasks,w,1) if j==0 and self.spline_knots is not None else
                                 torch.zeros(n_tasks,w,self.time_basis_rank,self.n_causes))
                    for j,w in enumerate(widths))
            self.wide_binary = nn.ParameterList(nn.Parameter(torch.zeros(n_tasks,w,2)) for w in widths)
            self.wide_binary_bias = nn.Embedding(n_tasks,2)
            nn.init.zeros_(self.wide_binary_bias.weight)
            self.wide_lab = nn.ParameterList(nn.Parameter(torch.zeros(n_tasks,w,6)) for w in widths)
            self.interaction_gate = nn.Parameter(torch.zeros(n_tasks,4 if self.log_quantiles else 3))
            if self.members>1:
                # TabM first-layer diversity adapter R_0 (random signs +/-1 perturbed) + output scale S_out = 1
                signs_r = torch.where(torch.arange(self.members*hidden).reshape(self.members, hidden) % 2 == 0, 1., -1.)
                signs_c = torch.where((torch.arange(self.members*hidden).reshape(self.members, hidden) + 1) % 2 == 0, 1., -1.)
                self.member_r_in = nn.Parameter(signs_r + .1 * torch.randn(self.members, hidden))
                self.member_c_in = nn.Parameter(signs_c + .1 * torch.randn(self.members, hidden))
                self.member_input = nn.Parameter(torch.ones(self.members,hidden)+.08*torch.randn(self.members,hidden))
                self.member_output = nn.Parameter(torch.ones(self.members,h_out))

    @staticmethod
    def wide_input(batch,name):
        x = batch[name]
        return torch.cat((x,batch['residual_'+name]),dim=1) if 'residual_'+name in batch else x

    def _project_hazard(self, z, basis, dtype):
        if basis is None:
            return z.to(dtype).unflatten(-1, (self.bins, self.n_causes))
        if z.shape[-1] == 1:
            return z[..., None].expand(*z.shape[:-1], len(basis), self.n_causes).to(dtype)
        return torch.einsum('bm,...mc->...bc', basis.to(z.dtype), z.unflatten(-1,(self.head_bins,self.n_causes))).to(dtype)

    def _expand_time_term(self, z, dtype, basis):
        if z.ndim == 2:
            if self.spline_knots is not None:
                return self._project_hazard(z, basis, dtype)
            return z[:, None].expand(-1, self.bins, -1).to(dtype)
        return torch.einsum('nmc,bm->nbc', z, basis.to(z.dtype)).to(dtype)

    def forward(self, batch, *, hazard_days=None, rate_offset=None):
        task = batch['task']
        dtype = batch['donor'].dtype
        spline = self.spline_knots is not None
        if hazard_days is not None and not spline:
            raise ValueError('continuous hazard evaluation requires spline heads')
        if rate_offset is not None:
            # Registered residual screen only: additive on the final log-rate (after the shared
            # donor term), never on gate inputs, and not a learned parameter of this network.
            if not spline:
                raise ValueError('rate_offset requires the registration spline rate map')
            rate_offset = torch.as_tensor(rate_offset, dtype=dtype, device=task.device)
            if rate_offset.ndim == 3:
                rate_offset = rate_offset.unsqueeze(1)
            members = self.members if self.wide and self.rezero else 1
            if (hazard_days is not None or rate_offset.ndim != 4 or rate_offset.shape[0] != len(task)
                    or rate_offset.shape[1] not in (1, members)
                    or rate_offset.shape[-2:] != (self.bins, self.n_causes)
                    or not torch.isfinite(rate_offset).all()):
                raise ValueError('rate_offset must be finite [B, members|1, bin, cause] on the production bin grid')
        basis = (self.time_basis if hazard_days is None else
                 torch.from_numpy(spline_basis(hazard_days, self.spline_knots)).to(task.device))
        proj = basis if spline else None
        s_d, s_r, s_m = (adapter(stem(batch[name]),task,batch.get('residual_'+name))
                         for name,stem,adapter in zip(('donor','recipient','compat'),self.static,self.residual))
        d = self.gates[0](s_d)
        hist_delta = self.history(s_r, batch['history'], batch['days'], batch['present'])
        if self.members > 1 and isinstance(self.gates[1], nn.Sequential):
            # Full-depth TabM parallel submodels across recipient and compatibility trunks!
            r_mem = self.gates[1]((s_r + hist_delta)[:, None] * self.member_r_in[None])  # (B, M, H)
            m_mem = self.gates[2](s_m[:, None] * self.member_c_in[None])                  # (B, M, H)
            d_mem = d[:, None].expand_as(r_mem)
            tokens_mem = torch.stack((d_mem, r_mem, m_mem), dim=2)                        # (B, M, 3, H)
            width = d.shape[-1] // self.heads
            q_mem = self.query(torch.cat((r_mem, m_mem), dim=-1)).reshape(len(d), self.members, self.heads, width)
            k_mem = self.key(tokens_mem).reshape(len(d), self.members, 3, self.heads, width)
            v_mem = self.value(tokens_mem).reshape_as(k_mem)
            w_mem = (torch.einsum('bmhd,bmthd->bmth', q_mem, k_mem) / width**.5).softmax(2)
            c_mem = (w_mem[..., None] * v_mem).sum(2).flatten(2)                          # (B, M, H)
            ad_d, ad_r, ad_c = (1. + layer(task).tanh() for layer in (self.adapter_d, self.adapter_r, self.adapter_c))
            lat_d = d * ad_d
            lat_r_mem = r_mem * ad_r[:, None]
            lat_c_mem = c_mem * ad_c[:, None]
            latents = (lat_d, lat_r_mem.mean(1), lat_c_mem.mean(1))
        else:
            r = self.gates[1](s_r) + hist_delta
            m = self.gates[2](s_m)
            tokens = torch.stack((d, r, m), dim=1)
            width = d.shape[-1]//self.heads
            query = self.query(torch.cat((r,m),dim=-1)).reshape(len(d),self.heads,width)
            key = self.key(tokens).reshape(len(d),3,self.heads,width)
            value = self.value(tokens).reshape_as(key)
            weights = (torch.einsum('bhd,bthd->bth',query,key)/width**.5).softmax(1)
            c = (weights[...,None]*value).sum(1).flatten(1)
            latents = tuple(a*(1. + layer(task).tanh()) for a, layer in zip((d, r, c), (self.adapter_d, self.adapter_r, self.adapter_c)))
            lat_r_mem = lat_c_mem = None

        donor, recipient, compatibility = [self._project_hazard(head(v),proj,dtype) for head, v in
                                           zip((self.logit_d, self.logit_r, self.logit_c), latents)]
        bias = self._project_hazard(self.time_bias(task),proj,dtype)
        valid = torch.arange(self.n_causes, device=task.device) < self.active[task, None]
        raw,lab_blocks = _readout(self.lab,latents,dtype)
        binary,binary_blocks = _readout(self.binary,latents,dtype)
        member = {}
        if self.wide:
            design = [self.wide_input(batch,k) for k in ('donor','recipient','compat')]
            if self.time_basis_rank == 1:
                term = [torch.einsum('nd,ndc->nc',x,w[task]).to(dtype) for x,w in zip(design,self.wide_coeff)]
            else:
                term = [torch.einsum('nd,ndc->nc',x,w[task]).to(dtype) if w.ndim == 3 else
                        torch.einsum('nd,ndmc->nmc',x,w[task]).to(dtype) for x,w in zip(design,self.wide_coeff)]
            bt = [torch.einsum('nd,ndo->no',x,w[task]).to(dtype) for x,w in zip(design,self.wide_binary)]
            lt = [torch.einsum('nd,ndo->no',x,w[task]).to(dtype) for x,w in zip(design,self.wide_lab)]
            if self.ple:
                for idx_b, (h, x) in enumerate(zip(self.ple, design)):
                    p_out = h(x, task).to(dtype)
                    if self.time_basis_rank > 1 and not (spline and idx_b == 0):
                        p_out = p_out.reshape(len(task), self.time_basis_rank, self.n_causes)
                    term[idx_b] = term[idx_b] + p_out
            if self.ple_lab:
                lt = [z + h(x, task).to(dtype) for z, h, x in zip(lt, self.ple_lab, design)]
            wd,wr,wc = (self._expand_time_term(z, dtype, basis) for z in term)
            donor = wd
            if self.rezero:
                gate = self.interaction_gate[task].to(dtype)
                recipient = wr+gate[:,0,None,None]*recipient
                compatibility = wc+gate[:,1,None,None]*compatibility
                bt = [z+gate[:,2,None]*b for z,b in zip(bt,binary_blocks.unbind(1)[:3])]
                if self.log_quantiles:
                    lt = [z+gate[:,3,None]*b for z,b in zip(lt,lab_blocks.unbind(1)[:3])]
                if self.members>1:
                    if lat_r_mem is not None:
                        r0 = self._project_hazard(self.logit_r(lat_r_mem),proj,dtype)
                        c0 = self._project_hazard(self.logit_c(lat_c_mem*self.member_input[None])*self.member_output[None],proj,dtype)
                        r_mem_logits = wr[:,None]+gate[:,0,None,None,None]*r0
                        c_mem_logits = wc[:,None]+gate[:,1,None,None,None]*c0
                        recipient = r_mem_logits.mean(1)
                        compatibility = c_mem_logits.mean(1)
                    else:
                        c0 = self._project_hazard(self.logit_c(latents[2][:,None]*self.member_input)*self.member_output,proj,dtype)
                        c_mem_logits = wc[:,None]+gate[:,1,None,None,None]*c0
                        r_mem_logits = recipient[:,None].expand_as(c_mem_logits)
                        compatibility = c_mem_logits.mean(1)
                    others = r_mem_logits+c_mem_logits+bias[:,None]
                    raw_member = donor[:,None]+others
                    if rate_offset is not None:
                        raw_member = raw_member + rate_offset
                        others = others + rate_offset
                        c_mem_logits = c_mem_logits + rate_offset
                    mask = valid[:,None,None]
                    member['member_logits'] = (_daily_logits_from_log_rates(raw_member,mask) if spline else
                                               F.pad(raw_member.masked_fill(~mask,-torch.inf),(1,0)))
                    member['member_relative'] = F.pad(others,(1,0))
                    member['member_recipient'] = r_mem_logits
                    member['member_compat'] = c_mem_logits
            else:
                recipient,compatibility = wr,wc
            binary_blocks = torch.stack((*bt,self.wide_binary_bias(task).to(dtype)),dim=1)
            binary = binary_blocks.sum(1)
            if self.log_quantiles:
                # Replace lab_blocks first 3 components with wide+gated-deep 3-block terms!
                lab_blocks = torch.stack((*lt, lab_blocks[:, 3]), dim=1)
                raw = lab_blocks.sum(1)
        relative = F.pad(recipient+compatibility+bias, (1, 0))
        combined = donor+recipient+compatibility+bias
        if rate_offset is not None:
            pooled_offset = rate_offset[:, 0] if rate_offset.shape[1] == 1 else rate_offset.mean(dim=1)
            combined = combined + pooled_offset
            relative = relative + F.pad(pooled_offset, (1, 0))
            compatibility = compatibility + pooled_offset
        if spline:
            member['log_rates'] = combined
        logits = (_daily_logits_from_log_rates(combined,valid[:,None]) if spline else
                  F.pad(combined.masked_fill(~valid[:, None], -torch.inf), (1, 0)))
        if self.uncertainty is not None:
            member['task_logvar'] = 2.*self.uncertainty(task).tanh()
        if self.log_quantiles:
            offset = self.lab_task(task).to(dtype)
            raw = raw+offset
            lab_blocks = torch.cat((lab_blocks[:,:3],lab_blocks[:,3:]+offset[:,None]),dim=1)
            # Direct additive log1p(SCr) median for exact 3-block Shapley on expm1(mid_raw), with positive softplus half-widths!
            if self.wide:
                mid_raw = raw[:, :2]
                mid = mid_raw.clamp(min=0., max=4.)
                low = (mid - F.softplus(raw[:, 2:4])).clamp(min=0.)
                high = (mid + F.softplus(raw[:, 4:])).clamp(max=4.5)
                member['quantiles'] = torch.stack((low,mid,high),dim=-1)
                mean = torch.expm1(mid_raw.clamp(min=-2., max=4.))
                sigma = self.sigma_floor+(high-low)/2.
                lab_out_blocks = torch.cat((lab_blocks[:, :3, :2], lab_blocks[:, 3:, :2]), dim=1)
            else:
                mid = F.softplus(raw[:,:2])
                low = mid*raw[:,2:4].sigmoid()
                high = mid+F.softplus(raw[:,4:])
                member['quantiles'] = torch.stack((low,mid,high),dim=-1)
                mean,sigma = raw[:,:2].exp(),self.sigma_floor+(high-low)/2.
                lab_out_blocks = lab_blocks[..., :2]
        else:
            mean,sigma = 25.*raw[:,:2].sigmoid(),self.sigma_floor+F.softplus(raw[:,2:])
            lab_out_blocks = lab_blocks[..., :2]
        return {'logits':logits, 'relative':relative, 'blocks':(donor, recipient, compatibility, bias),
                'binary':binary, 'binary_blocks':binary_blocks, 'lab_blocks':lab_out_blocks,
                'mean':mean, 'sigma':sigma, 'latents':(d, latents[1]),**member}


def _loss(pred, batch, pairs, denom, cfg):
    if 'member_logits' in pred:
        core = {k:v for k,v in pred.items() if k not in ('member_logits','member_relative')}
        return torch.stack([_loss(dict(core,logits=a,relative=b),batch,pairs,denom,cfg)
                            for a,b in zip(pred['member_logits'].unbind(1),pred['member_relative'].unbind(1))]).mean()
    logits = pred['logits']
    normalizer = _daily_normalizer(logits[...,1:])[0]
    row = torch.arange(len(logits), device=logits.device)
    valid = batch['known']
    e = batch['event'] > 0
    eta = logits[row, batch['event_bin'], batch['event']]
    nll = (normalizer*batch['exposure']).sum(1) + torch.where(e, normalizer[row, batch['event_bin']]-eta, 0.)
    precision = pred.get('task_logvar')
    def weighted(z,which,mask):
        if precision is None:
            return z[mask].sum()/denom[which]
        lv = precision[:,which]
        if z.ndim==2:
            lv = lv[:,None]
        return (z*torch.exp(-lv)+lv)[mask].sum()/denom[which]

    loss = weighted(nll,0,valid)
    binary, labs, mean, sigma = batch['binary'], batch['labs'], pred['mean'], pred['sigma']
    known = binary >= 0
    bce = F.binary_cross_entropy_with_logits(pred['binary'],binary.clamp_min(0).to(mean.dtype),reduction='none')
    loss = loss+weighted(bce,1,known)
    obs = torch.isfinite(labs)
    err = torch.where(obs, labs, mean.detach()) - mean
    gaussian = .5*(err/sigma).square()+sigma.log()
    if 'quantiles' in pred:
        q = pred['quantiles']
        levels = q.new_tensor([.05,.5,.95])
        lab_error = torch.where(obs,labs.clamp_min(0.),mean.detach().clamp_min(0.)).log1p()[...,None]-q
        loss = loss+weighted(torch.maximum(levels*lab_error,(levels-1)*lab_error).mean(-1),2,obs)
    else:
        loss = loss+gaussian[obs].sum()/denom[2]
    if pairs:
        i,j,k,a,b = torch.as_tensor([p[:5] for p in pairs], device=logits.device).T
        discordant = a >= 0
        if cfg['pair'] and discordant.any():
            ii,jj,kk,aa,bb = (x[discordant] for x in (i,j,k,a,b))
            key = pred['relative']
            conditional_logits = pair_log_odds(key[ii,kk], key[jj,kk], aa,bb)
            if 'log_rates' in pred:
                with_no_event = (aa==0)|(bb==0)
                event_odds = pair_log_odds(logits[ii,kk], logits[jj,kk], aa,bb)
                conditional_logits = torch.where(with_no_event,event_odds,conditional_logits)
            loss = loss + cfg['pair']*F.softplus(-conditional_logits).sum()/denom[3]
        both = obs[i] & obs[j]
        if cfg['pair_lab'] and both.any():
            variance = sigma[i].square() + sigma[j].square()
            loss = loss + cfg['pair_lab']*.5*((err[i]-err[j]).square()/variance+variance.log())[both].sum()/denom[4]
        if cfg['pair_cif']:
            delta = batch['pair_ipcw'][i] - batch['pair_ipcw'][j]
            good = torch.isfinite(delta)
            if good.any():
                risk = torch_cif(logits, batch['pair_exposure'])[:, 0]
                loss = loss + cfg['pair_cif']*(risk[i[good]]-risk[j[good]]-delta[good]).square().sum()/denom[5]
    return loss


def _seed_state(device):
    return torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == 'cuda' else None


def _restore(state, device):
    torch.set_rng_state(state[0].cpu())
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1].cpu(), device)


def _slices(n, micro, pairs):
    second = {p[1] for p in pairs}
    start = 0
    while start < n:
        end = min(n, start+micro)
        if end in second:
            end = end-1 if end-1 > start else end+1
        yield start, end
        start = end


def _horizon_probs(pred,duration):
    if 'member_logits' in pred:
        return torch.stack([torch_horizon_probabilities(z[:,None],duration)
                            for z in pred['member_logits'].unbind(1)]).mean(0)
    return torch_horizon_probabilities(pred['logits'][:,None],duration)


def _horizon_penalty(risk,task,target,w,cfg):
    if risk.ndim != 3 or risk.shape[:2] != target.shape or w.shape != target.shape:
        raise ValueError('horizon scoring requires a full state simplex, aligned targets and weights')
    brier, crnll, ranks = [], [], []
    for t in torch.unique(task):
        for j in range(risk.shape[1]):
            keep = (task==t)&(w[:,j]>0)&(target[:,j]>=0)
            if keep.any():
                y,p,a = target[keep,j].long(),risk[keep,j],w[keep,j]
                one = F.one_hot(y, num_classes=risk.shape[-1])
                brier.append((a*(one-p).square().sum(-1)).sum()/a.sum())
                if cfg.get('crnll_aux'):
                    prob = p.gather(1,y[:,None]).squeeze(1)
                    crnll.append(-(a*prob.clamp_min(torch.finfo(prob.dtype).tiny).log()).sum()/a.sum())
                case,control = y==1,y!=1
                if cfg.get('rank_aux') and case.any() and control.any():
                    weight = a[case,None]*a[None,control]
                    p1 = p[:,1]
                    ranks.append((weight*F.softplus((p1[None,control]-p1[case,None])/.15)).sum()/weight.sum())
    loss = risk.sum()*0.
    if brier and cfg.get('brier_aux', 0.):
        loss = loss+cfg['brier_aux']*torch.stack(brier).mean()
    if crnll and cfg.get('crnll_aux', 0.):
        loss = loss+cfg['crnll_aux']*torch.stack(crnll).mean()
    if ranks:
        loss = loss+cfg['rank_aux']*torch.stack(ranks).mean()
    return loss


def _attempt(model, batch, pairs, cfg, micro, bf16, capacity, device, dtype, state):
    n = len(batch['task'])
    slices = list(_slices(n, micro, pairs))
    def forward(start, stop, phase):
        if capacity is not None and capacity(phase, start, stop):
            raise torch.OutOfMemoryError('effective batch test capacity')
        data = {k:v[start:stop].to(device=device, dtype=dtype if v.is_floating_point() else v.dtype) for k,v in batch.items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            return model(data), data

    penalty = cfg['hsic'] or cfg['dcor']
    with_aux = (cfg.get('brier_aux',0.) or cfg.get('crnll_aux',0.) or cfg.get('rank_aux',0.)) and 'horizon_target' in batch
    gradient = risk_gradient = None
    if penalty or with_aux:
        with torch.no_grad():
            hidden,risks = [],[]
            for a,b in slices:
                pred,v = forward(a,b,'forward')
                if penalty:
                    hidden.append(pred['latents'])
                if with_aux:
                    risks.append(_horizon_probs(pred,v['horizon_duration']))
        if penalty:
            d,r = (torch.cat(parts).double().requires_grad_() for parts in zip(*hidden))
            hsic, dcor = dependence(d,r,*cfg['bandwidth'],cfg['distance_block'])
            gradient = torch.autograd.grad(cfg['hsic']*hsic+cfg['dcor']*dcor,(d,r))
        if with_aux:
            p = torch.cat(risks).double().requires_grad_()
            adj = _horizon_penalty(p,batch['task'].to(device),batch['horizon_target'].to(device),
                                   batch['horizon_weight'].to(device),cfg)
            risk_gradient, = torch.autograd.grad(adj,p)
        _restore(state,device)
    denom = [batch['known'].sum(), (batch['binary'] >= 0).sum(), torch.isfinite(batch['labs']).sum(),
             sum(p[3] >= 0 for p in pairs),
             sum(int((torch.isfinite(batch['labs'][i]) & torch.isfinite(batch['labs'][j])).sum()) for i,j,*_ in pairs),
             sum(bool(torch.isfinite(batch['pair_ipcw'][[i,j]]).all()) for i,j,*_ in pairs) if cfg['pair_cif'] else 0]
    denom = [max(1, int(x)) for x in denom]
    for start, stop in slices:
        pred, data = forward(start, stop, 'backward')
        here = [(i-start,j-start,*other) for i,j,*other in pairs if start <= i < stop]
        loss = _loss(pred, data, here, denom, cfg)
        if gradient is not None:
            loss = loss + sum((z*dg[start:stop].to(z.dtype)).sum() for z,dg in zip(pred['latents'], gradient))
        if risk_gradient is not None:
            p = _horizon_probs(pred,data['horizon_duration'])
            loss = loss+(p*risk_gradient[start:stop].to(p.dtype)).sum()
        loss.backward()


def update(model, optimizer, batch, pairs, cfg, micro, bf16, capacity):
    parameter = next(model.parameters())
    device, dtype = parameter.device, parameter.dtype
    if micro < 1 or any(j != i+1 for i,j,*_ in pairs):
        raise ValueError('microbatch replay requires adjacent intact mate units and a positive limit')
    limit, state, retries = (2 if pairs else 1), _seed_state(device), 0
    while True:
        _restore(state, device)
        optimizer.zero_grad(set_to_none=True)
        try:
            _attempt(model, batch, pairs, cfg, micro, bf16, capacity, device, dtype, state)
        except torch.OutOfMemoryError:
            if micro <= limit:
                raise
        else:
            break
        micro = max(limit, micro//2)
        retries += 1
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
        raise FloatingPointError('nonfinite v7 update; optimizer not stepped')
    try:
        optimizer.step()
    except torch.OutOfMemoryError as exc:
        raise RuntimeError('optimizer step exhausted memory; restart from the last committed epoch') from exc
    return micro, retries


def checkpoint(path, model, optimizer, provenance, epoch, micro, *, scheduler=None):
    path = Path(path)
    tmp = None
    try:
        with NamedTemporaryFile(mode='wb', dir=path.parent, suffix='.tmp', prefix=path.stem+'-', delete=False) as stream:
            tmp = Path(stream.name)
            torch.save({'provenance':provenance, 'model':model.state_dict(), 'optimizer':optimizer.state_dict(),
                        'scheduler':None if scheduler is None else scheduler.state_dict(),
                        'rng':_seed_state(next(model.parameters()).device), 'epoch':epoch, 'micro':micro}, stream)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def load_checkpoint(path, model, optimizer, provenance, *, scheduler=None):
    device = next(model.parameters()).device
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload['provenance'] != provenance or (payload['scheduler'] is None)!=(scheduler is None):
        raise ValueError('checkpoint configuration, folds or source changed')
    model.load_state_dict(payload['model'])
    if scheduler is not None:
        scheduler.load_state_dict(payload['scheduler'])
    optimizer.load_state_dict(payload['optimizer'])
    _restore(payload['rng'], device)
    return payload['epoch'], payload['micro']
