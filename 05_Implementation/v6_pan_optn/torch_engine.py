from pathlib import Path
from tempfile import TemporaryDirectory
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .maths import competing_nll, trajectory


def rate_nll(rates, knots, time, event):
    dt = torch.minimum((time[:, None] - knots[:-1]).clamp_min(0), knots.diff())
    cumulative = (rates.sum(-1)*dt).sum(-1)
    b = torch.bucketize(time.contiguous(), knots[1:-1].contiguous(), right=True)
    j = (event-1).clamp_min(0)
    r = rates[torch.arange(len(time), device=time.device), b, j]
    return cumulative - torch.where((event > 0) & (time <= knots[-1]), r.log(), 0.)


def torch_trajectory(rates, knots):
    total = rates.sum(-1)
    h = total*knots.diff()
    start = torch.cat((torch.zeros_like(h[:, :1]), h[:, :-1].cumsum(-1)), dim=1)
    safe = torch.where(total > 0, total, 1.)
    increments = (torch.exp(-start)*(-torch.expm1(-h))/safe)[..., None]*rates
    return torch.exp(-h.cumsum(-1)), increments.cumsum(1)


class CausalRectilinearSequenceEncoder(nn.Module):
    def __init__(self, features, hidden, time_unit):
        super().__init__()
        self.hidden,self.time_unit = hidden,time_unit
        self.token = nn.Linear(features,hidden)
        self.cell = nn.GRUCell(hidden,hidden)
        self.decay = nn.Parameter(torch.zeros(hidden))
        self.score = nn.Linear(hidden,1,bias=False)

    def forward(self, values, days, mask):
        shape = values.shape[:-2]
        length = values.shape[-2]
        if not length:
            return values.new_zeros((*shape,self.hidden))
        v = values.flatten(0,-3)
        t = days.flatten(0,-2)
        ok = mask.flatten(0,-2) & torch.isfinite(t) & (t<=0)
        v = torch.where(ok[...,None],v,0.)
        t = torch.where(ok,t,0.)
        h = v.new_zeros((len(v),self.hidden))
        when = t.new_zeros(len(v))
        seen = torch.zeros(len(v),dtype=torch.bool,device=v.device)
        rate = F.softplus(self.decay)/self.time_unit
        tokens = self.token(v).tanh()
        states = []
        for i in range(length):
            accept = ok[:,i]
            dt = torch.where(accept&seen,(t[:,i]-when).clamp_min(0),0.)
            h0 = h*torch.exp(-dt[:,None]*rate)
            proposed = self.cell(tokens[:,i],h0)
            h = torch.where(accept[:,None],proposed,h)
            when = torch.where(accept,t[:,i],when)
            seen = seen|accept
            states.append(h*torch.exp(t[:,i,None]*rate))
        z = torch.stack(states,dim=1)
        scores = self.score(z).squeeze(-1).to(z.dtype)
        weights = torch.softmax(scores.masked_fill(~ok,torch.finfo(scores.dtype).min),dim=1)*ok
        return (weights[...,None]*z).sum(1).reshape(*shape,self.hidden)


class RiskNet(nn.Module):
    def __init__(self, n_features, n_donor, hidden, bins, causes, binary, labs, *,
                 seq_features=0, time_unit=365., alignment_weight=0.):
        super().__init__()
        self.n_donor, self.bins, self.causes, self.labs = n_donor, bins, causes, labs
        self.alignment_weight = alignment_weight
        self.donor = (nn.Sequential(nn.Linear(n_donor,hidden//2),nn.SiLU(),nn.Linear(hidden//2,hidden//2),nn.SiLU())
                      if n_donor else None)
        self.recipient = nn.Sequential(nn.Linear(n_features-n_donor,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        self.sequence = CausalRectilinearSequenceEncoder(seq_features,hidden//2,time_unit) if seq_features else None
        self.context = nn.Linear(hidden//2,hidden,bias=False) if seq_features else None
        self.context_gate = nn.Linear(hidden,hidden) if seq_features else None
        self.common = nn.Sequential(nn.Linear(hidden + (hidden//2 if n_donor else 0),hidden),
                                    nn.LayerNorm(hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        self.head = nn.Linear(hidden,bins*causes + 3*labs)
        self.binary = binary
        self.recipient_logit = nn.Linear(hidden,binary) if binary else None
        self.donor_logit = nn.Linear(hidden//2,binary,bias=False) if binary and n_donor else None

    def forward(self,x,history=None,*,with_alignment=False):
        z = self.recipient(x[...,self.n_donor:])
        if self.sequence is not None:
            z = z + self.context_gate(z).sigmoid()*self.context(self.sequence(*history))
        donor = self.donor(x[...,:self.n_donor]) if self.donor is not None else None
        joint = z if donor is None else torch.cat((donor,z),dim=-1)
        v = self.head(self.common(joint))
        if self.recipient_logit is not None:
            logit = self.recipient_logit(z)
            if self.donor_logit is not None:
                logit = logit+self.donor_logit(donor)
            h = self.bins*self.causes
            v = torch.cat((v[...,:h],logit,v[...,h:]),dim=-1)
        if not with_alignment:
            return v
        if donor is None or not self.alignment_weight:
            return v,None
        left,right = donor.to(x.dtype),z[...,:donor.shape[-1]].to(x.dtype)
        return v,(F.normalize(left,dim=-1)*F.normalize(right,dim=-1)).sum(-1).square()

    def decode(self, raw, time_unit):
        nh = self.bins*self.causes
        r, b, l = torch.split(raw, (nh, self.binary, 3*self.labs), dim=-1)
        rates = (F.softplus(r.reshape(*r.shape[:-1], self.bins, self.causes)) + 1e-6)/time_unit
        q = F.softplus(l.reshape(*l.shape[:-1], self.labs, 3)).cumsum(-1)
        return rates, b, q


def _counts(batch):
    mask, event, binary, lab = (batch[k] for k in ('mask', 'event', 'binary', 'lab'))
    b = (binary >= 0) & mask[..., None]
    pair = (b[:, 0] & b[:, 1]) & (binary[:, 0] != binary[:, 1])
    return [max(1, int(k.sum())) for k in (mask & (event >= 0), b, torch.isfinite(lab) & mask[..., None], pair,mask)]


def loss_sum(model, batch, knots, denom, time_unit, pair_weight, bf16):
    x = batch['x']
    history = (batch['visits'],batch['visit_days'],batch['visit_mask']) if 'visits' in batch else None
    with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=bf16):
        raw,alignment = model(x,history,with_alignment=True)
    if bf16:
        raw = raw.float()
    rates, logits, q = model.decode(raw, time_unit)
    mask, event, t = (batch[k] for k in ('mask', 'event', 'time'))
    good = mask & (event >= 0)
    yb, yl = batch['binary'], batch['lab']
    d = torch.where(good, event, 0)
    day = torch.where(good, t, 0.)
    hazard = rate_nll(rates.flatten(0, 1), knots, day.flatten(), d.flatten()).reshape_as(t)
    known_bin = (yb >= 0) & mask[..., None]
    binloss = F.binary_cross_entropy_with_logits(logits, yb.clamp_min(0), reduction='none')
    known_lab = torch.isfinite(yl) & mask[..., None]
    err = torch.where(known_lab, yl, 0.)[..., None]-q
    quantiles = q.new_tensor([.05, .50, .95])
    lloss = torch.maximum(err*quantiles, err*(quantiles-1.)).mean(-1)
    discordant = known_bin[:, 0] & known_bin[:, 1] & (yb[:, 0] != yb[:, 1])
    pairloss = F.softplus(-(yb[:, 0]-yb[:, 1])*(logits[:, 0]-logits[:, 1]))
    out = ((hazard*good).sum()/denom[0] + (binloss*known_bin).sum()/denom[1]
           + (lloss*known_lab).sum()/denom[2] + pair_weight*(pairloss*discordant).sum()/denom[3])
    if alignment is not None:
        out = out + model.alignment_weight*(alignment*mask).sum()/denom[4]
    return out


def update(model, optimizer, cpu_batch, knots, time_unit, pair_weight, micro, bf16, capacity=None):
    n = len(cpu_batch['x'])
    denom = _counts(cpu_batch)
    device = next(model.parameters()).device
    while True:
        size = min(n,micro)
        optimizer.zero_grad(set_to_none=True)
        try:
            for lo in range(0, n, size):
                if capacity is not None and min(size, n-lo) > capacity:
                    raise torch.OutOfMemoryError('preflight capacity probe')
                batch = {k: v[lo:lo+size].to(device) for k, v in cpu_batch.items()}
                loss = loss_sum(model, batch, knots, denom, time_unit, pair_weight, bf16)
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite effective batch objective')
                loss.backward()
                del batch, loss
        except torch.OutOfMemoryError:
            batch = loss = None
            if size == 1:
                raise
            micro = max(1, size//2)
        else:
            break
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
    optimizer.step()
    return micro


def save_checkpoint(path, model, optimizer, provenance, epoch, device, micro):
    tmp = path.with_suffix('.tmp')
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'provenance': provenance,
                'epoch': epoch, 'microbatch': micro, 'rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, model, optimizer, provenance, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['provenance'] != provenance:
        raise ValueError('checkpoint does not match source, split and model provenance')
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['rng'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['cuda_rng'], device)
    return int(state['epoch']), int(state['microbatch'])


def bundles(train, pair):
    tr = np.asarray(train, dtype=np.int64)
    paired, solo = tr[pair[tr] >= 0], tr[pair[tr] < 0]
    pairs = paired[np.argsort(pair[paired], kind='stable')]
    if len(pairs) % 2 or not np.array_equal(pair[pairs[::2]], pair[pairs[1::2]]):
        raise ValueError('a mate kidney was separated from its proper group')
    return np.concatenate((pairs.reshape(-1, 2), np.c_[solo, np.full(len(solo), -1)]))


def _history_tensors(study,index,scaler):
    from .registry_inputs import gather_history
    v,d,m = gather_history(study,index)
    return tuple(torch.from_numpy(a) for a in (scaler.transform(v),d,m))


def _batch(study,index,scaler,donor_columns,history_scaler):
    at = np.maximum(index,0)
    b = {'x':torch.from_numpy(scaler.transform(study['x'][at],donor_columns)), 'mask':torch.from_numpy(index>=0),
         'event':torch.from_numpy(study['cause'][at].astype(np.int64)),
         'time':torch.from_numpy(study['time'][at].astype(np.float32)),
         'binary':torch.from_numpy(study['binary'][at].astype(np.float32)),
         'lab':torch.from_numpy(study['lab'][at].astype(np.float32))}
    if history_scaler is not None:
        b['visits'],b['visit_days'],b['visit_mask'] = _history_tensors(study,index,history_scaler)
    return b


def fit_predict(study,proper,predict,scaler,knots,causes,n_donor,config,seed,path,provenance,device,bf16,*,history_scaler=None):
    torch.manual_seed(seed)
    seq = 2*study['seq_values'].shape[-1] if history_scaler is not None else 0
    net = RiskNet(2*study['x'].shape[-1],2*n_donor,config['hidden'],len(knots)-1,causes,
                  study['binary'].shape[-1],study['lab'].shape[-1],seq_features=seq,time_unit=config['time_unit'],
                  alignment_weight=config.get('alignment_weight',0.)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=config['lr'], weight_decay=config['weight_decay'], foreach=False)
    grid = torch.tensor(knots, dtype=torch.float32, device=device)
    tr = bundles(proper, study['pair'])
    epoch0, micro = load_checkpoint(path, net, opt, provenance, device) if path.exists() else (0,config['microbatch'])
    for epoch in range(epoch0, config['epochs']):
        order = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(len(tr))
        net.train()
        for lo in range(0, len(tr), config['batch']):
            batch = _batch(study,tr[order[lo:lo+config['batch']]],scaler,n_donor,history_scaler)
            micro = update(net, opt, batch, grid, config['time_unit'], config['pair_weight'], micro, bf16)
        save_checkpoint(path, net, opt, provenance, epoch+1, device, micro)
    net.eval()
    r_all, p_all, q_all = [], [], []
    with torch.no_grad():
        for lo in range(0, len(predict), micro):
            idx = predict[lo:lo+micro]
            x = torch.from_numpy(scaler.transform(study['x'][idx],n_donor)).to(device)
            history = (tuple(a.to(device) for a in _history_tensors(study,idx,history_scaler))
                       if history_scaler is not None else None)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=bf16):
                raw = net(x,history)
            r, b, q = net.decode(raw.float(), config['time_unit'])
            r_all.append(r.cpu().numpy())
            p_all.append(b.sigmoid().cpu().numpy())
            q_all.append(q.cpu().numpy())
    return np.concatenate(r_all), np.concatenate(p_all), np.concatenate(q_all)


def _sequence_parity(device):
    from scipy.special import expit, softmax
    torch.manual_seed(211)
    m = CausalRectilinearSequenceEncoder(2,4,365.).double().to(device)
    x = np.array([[[.2,.7],[.4,1.],[.9,.5],[7.,8.]]])
    days = np.array([[-72.,-30.,-12.,5.]])
    mask = np.array([[True,False,True,True]])
    def npv(a):
        return a.detach().cpu().numpy()
    rate = np.logaddexp(0.,npv(m.decay))/365.
    def reference(x):
        h = np.zeros(4)
        states = []
        last = None
        for token,t,valid in zip(x[0],days[0],mask[0]):
            if not valid or t>0:
                continue
            if last is not None:
                h = h*np.exp(-rate*(t-last))
            z = np.tanh(npv(m.token.weight)@token+npv(m.token.bias))
            i = npv(m.cell.weight_ih)@z+npv(m.cell.bias_ih)
            j = npv(m.cell.weight_hh)@h+npv(m.cell.bias_hh)
            r,u = np.split(expit((i+j)[:8]),2)
            h = (1-u)*np.tanh(i[8:]+r*j[8:])+u*h
            last = t
            states.append(h*np.exp(rate*t))
        states = np.stack(states)
        w = softmax((states@npv(m.score.weight).T).ravel())
        return w@states
    xt = torch.tensor(x,device=device,requires_grad=True)
    v = m(xt,xt.new_tensor(days),torch.tensor(mask,device=device))
    v.sum().backward()
    e = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        u = np.zeros_like(x)
        u[i] = 1e-6
        e[i] = (reference(x+u).sum()-reference(x-u).sum())/2e-6
    return float(np.max(np.abs(npv(v)-reference(x)))),float(np.max(np.abs(npv(xt.grad)-e)))


def parity(device):
    device = torch.device(device)
    rates = np.array([[[.1, .2], [.03, .07]], [[.15, .02], [.04, .08]]])
    knots = [0., 3., 8.]
    t, e = [0., 5.], [1, 2]
    r = torch.tensor(rates, dtype=torch.float64, device=device, requires_grad=True)
    k = r.new_tensor(knots)
    value = rate_nll(r, k, r.new_tensor(t), torch.tensor(e, device=device))
    value.sum().backward()
    s, f = torch_trajectory(r.detach(), k)
    ns, nf = trajectory(rates, knots, knots[1:])
    forward = max(float(np.max(np.abs(value.detach().cpu().numpy()-competing_nll(rates, knots, t, e)))),
                  float(np.max(np.abs(s.cpu().numpy()-ns))), float(np.max(np.abs(f.cpu().numpy()-nf))))
    finite = np.empty_like(rates)
    eps = 1e-6
    for loc in np.ndindex(rates.shape):
        perturb = np.zeros_like(rates)
        perturb[loc] = eps
        finite[loc] = (competing_nll(rates+perturb, knots, t, e).sum()-competing_nll(rates-perturb, knots, t, e).sum())/(2*eps)
    grad = float(np.max(np.abs(r.grad.cpu().numpy()-finite)))

    seq_forward,seq_grad = _sequence_parity(device)
    forward,grad = max(forward,seq_forward),max(grad,seq_grad)
    torch.manual_seed(107)
    def factory():
        model = RiskNet(6,2,12,2,2,1,1,seq_features=2,alignment_weight=.015).double().to(device)
        return model, torch.optim.AdamW(model.parameters(), lr=.002, foreach=False)

    a, oa = factory()
    dtype = torch.float64
    batch = {'x': torch.arange(48, dtype=dtype).reshape(4, 2, 6)/30,
             'mask': torch.tensor([[True, True], [True, False], [True, True], [True, True]]),
             'event': torch.tensor([[1, 2], [0, -1], [2, 0], [1, 0]]),
             'time': torch.tensor([[0, 5], [2, 0], [7, 3], [3, 2]], dtype=dtype),
             'binary': torch.tensor([[[1], [0]], [[-1], [-1]], [[0], [0]], [[0], [1]]], dtype=dtype),
             'lab': torch.tensor([[[2.], [1.]], [[float('nan')], [0.]], [[2.], [4.]], [[2.], [1.5]]], dtype=dtype),
             'visits': torch.arange(48,dtype=dtype).reshape(4,2,3,2)/20,
             'visit_days': torch.tensor([-100.,-60.,-1.],dtype=dtype).expand(4,2,3),
             'visit_mask': (torch.arange(24).reshape(4,2,3)%4>0)}
    def delta(left, right):
        return max(float((a-b).abs().max().detach().cpu()) for a,b in zip(left.parameters(), right.parameters()))

    with TemporaryDirectory() as folder:
        cp = Path(folder)/'resume.pt'
        save_checkpoint(cp, a, oa, 'fixture', 0, device, 4)
        b, ob = factory()
        start, initial_cap = load_checkpoint(cp, b, ob, 'fixture', device)
        if start != 0 or initial_cap != 4:
            raise AssertionError('checkpoint position or batch size did not replay')
        update(a, oa, batch, k, 1., .2, 4, False)
        used = update(b, ob, batch, k, 1., .2, initial_cap, False, capacity=2)
        micro = delta(a, b)
        save_checkpoint(cp, b, ob, 'fixture', 1, device, used)
        c, oc = factory()
        start, resumed_cap = load_checkpoint(cp, c, oc, 'fixture', device)
        if start != 1 or resumed_cap != used:
            raise AssertionError('checkpoint position or batch size did not replay')
        update(b, ob, batch, k, 1., .2, used, False)
        update(c, oc, batch, k, 1., .2, resumed_cap, False)
        resume = delta(b, c)
    if not max(forward, grad, micro) <= 1e-6 or resume != 0 or used != 2:
        raise AssertionError('actual PyTorch forward, gradients, batch accumulation or resume failed')
    return {'torch_version': str(torch.__version__), 'device': device.type, 'forward_max_abs': forward,
            'grad_max_abs':grad,'sequence_forward_max_abs':seq_forward,'sequence_grad_max_abs':seq_grad,
            'microbatch_max_abs':micro,'resume_max_abs':resume,'microbatch_after_retry':used}
