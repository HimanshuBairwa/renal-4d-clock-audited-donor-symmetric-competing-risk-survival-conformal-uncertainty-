from copy import deepcopy
from hashlib import sha256
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from v6_pan_optn.experiments import Scale
from v6_pan_optn.maths import CensorKM, horizon_status
from v8_renal.ablation import ARMS, arm_families
from v8_renal.lanes import require_primary_families

from .events import day_exposure
from .network import OrganNet, _time_basis_matrix, checkpoint, dependence, load_checkpoint, update
from .registry_inputs import CAUSES, HISTORY_WIDTH, admitted_blocks, feature_view
from .release import FAMILIES


BLOCKS = ('donor','recipient','compat')
RESIDUALS = tuple('residual_'+b for b in BLOCKS)


def horizon_categories(time, cause, horizon, km):
    y, w = horizon_status(time, cause, horizon, km)
    event = (cause > 0) & (time <= horizon)
    return np.where(event, cause, y), w


class JointInput:
    def __init__(self, studies, proper, cfg, history):
        self.knots = np.asarray(cfg['registry']['daily_knots'],int)
        self.history = history
        arm = cfg['registry'].get('ablation_arm')
        if arm == ARMS[0]:
            require_primary_families(studies)
            require_primary_families(proper)
        elif arm is not None and not set(studies) <= set(arm_families(arm)):
            raise ValueError('unregistered ablation training family')
        if not studies or not set(studies) <= set(proper) or not set(studies) <= set(FAMILIES):
            raise ValueError('training studies and proper indices must identify registered families')
        self.studies = {n:studies[n] for n in FAMILIES if n in studies}
        self.offset = dict(zip(self.studies,np.r_[0,np.cumsum([len(v['fold']) for v in self.studies.values()])[:-1]]))
        self.scaler = {}
        self.arrays = {}
        view = cfg['torch'].get('feature_view','combined')
        architecture = cfg['torch']['architecture']
        blocks = {n:admitted_blocks(n,s,physiology=architecture.get('physiology',False),nephron=architecture.get('nephron',False))
                  for n,s in self.studies.items()}
        mul = 2 if view=='combined' else 1
        self.family_widths = [tuple(mul*blocks[n][k].shape[1] if n in blocks and cfg['torch']['feature_parity'] else 0
                                    for k in RESIDUALS) for n in FAMILIES]
        for key in (*BLOCKS,*RESIDUALS):
            if key in BLOCKS:
                sizes = {n:mul*a[key].shape[1] for n,a in blocks.items()}
            else:
                j = RESIDUALS.index(key)
                sizes = {n:self.family_widths[FAMILIES.index(n)][j] for n in blocks}
            width = max(sizes.values())
            parts = []
            for n,a in blocks.items():
                x = a[key]
                if sizes[n]:
                    data = feature_view(x,proper[n],view)
                    parts.append(np.pad(data,((0,0),(0,width-data.shape[1]))))
                else:
                    parts.append(np.zeros((len(x),width),'f4'))
            self.arrays[key] = np.concatenate(parts)
        self.arrays['task'] = np.concatenate([np.full(len(s['fold']),FAMILIES.index(n)) for n,s in self.studies.items()])
        lane = 'recorded' if history=='recorded' else 'strict'
        self.historical = {n:s['history_lanes'][lane] for n,s in self.studies.items() if history and 'history_lanes' in s}
        self.scaler['history'] = None
        train_history = []
        for n,s in self.historical.items():
            valid = np.zeros(len(s['seq_offsets'])-1,bool)
            valid[proper[n]] = True
            train_history.append(s['seq_values'][np.repeat(valid,np.diff(s['seq_offsets']))])
        if any(len(a) for a in train_history):
            self.scaler['history'] = Scale.fit(np.concatenate(train_history))
        self.time = np.concatenate([s['time'] for s in self.studies.values()])
        self.cause = np.concatenate([s['cause'] for s in self.studies.values()]).astype(int)
        if np.any((self.cause < -1) | (self.cause > np.array(CAUSES)[self.arrays['task']])):
            raise ValueError('cause outside the frozen task endpoint')
        self.pair = np.concatenate([s['pair'] if n=='kidney' else np.full(len(s['fold']),-1) for n,s in self.studies.items()])
        self.arrays['labs'] = self._labels('lab',np.nan,'f4')
        self.arrays['binary'] = self._labels('binary',-1,'i8')
        h = cfg['survival']['star_horizon_days']
        self.ipcw = np.full(len(self.time),np.nan)
        if 'kidney' in self.studies:
            k = self.offset['kidney']+proper['kidney']
            eligible = k[self.cause[k]>=0]
            if len(eligible):
                km = CensorKM.fit(self.time[eligible],self.cause[eligible])
                if km.at(h)>=cfg['survival']['censor_floor']:
                    y,w = horizon_status(self.time[eligible],self.cause[eligible],h,km)
                    self.ipcw[eligible] = (y==1)*w
        self.pair_exposure = day_exposure(self.knots,h+1).astype('f4')
        self.horizon_data = None
        if cfg['torch'].get('brier_aux') or cfg['torch'].get('crnll_aux') or cfg['torch'].get('rank_aux'):
            horizons = cfg['registry']['horizons']
            y = np.full((len(self.time),len(horizons)),-1,'f4')
            w = np.zeros_like(y)
            for name in self.studies:
                before = self.offset[name]+proper[name]
                before = before[self.cause[before]>=0]
                if not len(before):
                    continue
                k = CensorKM.fit(self.time[before],self.cause[before])
                for j,horizon in enumerate(horizons):
                    if k.at(horizon)>=cfg['survival']['censor_floor']:
                        y[before,j],w[before,j] = horizon_categories(self.time[before],self.cause[before],horizon,k)
            dur = day_exposure(self.knots,np.asarray(horizons)+1).astype('f4')
            self.horizon_data = y,w,dur

    def _labels(self,key,value,dtype):
        return np.concatenate([np.pad(s[key],((0,0),(0,2-s[key].shape[1])),constant_values=value).astype(dtype)
                               for s in self.studies.values()])

    def units(self, proper):
        r = np.concatenate([self.offset[n]+proper[n] for n in self.studies])
        if not len(r):
            raise ValueError('no proper training rows')
        pa = r[self.pair[r]>=0]
        pa = pa[np.argsort(self.pair[pa],kind='stable')]
        if len(pa)%2 or not np.array_equal(self.pair[pa[::2]],self.pair[pa[1::2]]):
            raise ValueError('a mate was separated before joint fitting')
        for key in ('donor','residual_donor'):
            if len(pa) and not np.array_equal(self.arrays[key][pa[::2]],self.arrays[key][pa[1::2]]):
                raise ValueError(f'a mate pair lacks identical {key} features')
        solo = r[self.pair[r]<0]
        return np.vstack((pa.reshape(-1,2),np.column_stack((solo,np.full(len(solo),-1)))))

    def get(self,idx,train):
        batch = {n:self.arrays[n][idx] for n in (*BLOCKS,*RESIDUALS,'task')}
        counts = np.zeros(len(idx),int)
        offsets = np.zeros(len(idx),int)
        for n,s in self.historical.items():
            if self.scaler['history'] is not None:
                loc = idx-self.offset[n]
                m = (loc>=0)&(loc<len(self.studies[n]['fold']))
                limits = s['seq_offsets']
                offsets[m] = limits[loc[m]]
                counts[m] = limits[loc[m]+1]-offsets[m]
        wide = counts.max(initial=0)
        present = np.arange(wide)<counts[:,None]
        v = np.full((len(idx),wide,HISTORY_WIDTH),np.nan,'f4')
        day = np.zeros((len(idx),wide),'f4')
        for n,s in self.historical.items():
            if wide:
                take = present & (batch['task'][:,None]==FAMILIES.index(n))
                row,col = np.where(take)
                j = offsets[row]+col
                v[take],day[take] = s['seq_values'][j],s['seq_days'][j]
        h = self.scaler['history']
        batch.update(history=h.transform(v) if h is not None else np.zeros((len(idx),0,2*HISTORY_WIDTH),'f4'),
                     days=day,present=present)
        if train:
            t,d = self.time[idx],self.cause[idx]
            known = d>=0
            cap = self.knots[-1]
            days = np.ceil(np.where(known,np.minimum(t,cap+1),0)).astype(int)
            event = np.where((d>0)&(days<=cap),d,0)
            bins = np.searchsorted(self.knots[1:-1],days,side='right')
            batch.update(exposure=day_exposure(self.knots,days).astype('f4'),event_bin=bins,event=event,known=known,
                         labs=self.arrays['labs'][idx],binary=self.arrays['binary'][idx],pair_ipcw=self.ipcw[idx].astype('f4'),
                         pair_exposure=np.broadcast_to(self.pair_exposure,(len(idx),len(self.pair_exposure))).copy())
            if self.horizon_data is not None:
                y,w,dur = self.horizon_data
                batch.update(horizon_target=y[idx],horizon_weight=w[idx],
                             horizon_duration=np.broadcast_to(dur,(len(idx),*dur.shape)).copy())
        return {k:torch.from_numpy(np.ascontiguousarray(v)) for k,v in batch.items()}

    def pack(self,units):
        idx = units[units>=0]
        at = np.r_[0,np.cumsum(np.sum(units>=0,axis=1))[:-1]]
        pairs = []
        for position,(i,j) in zip(at[units[:,1]>=0],units[units[:,1]>=0]):
            day,first,second = mate_category(self.time[[i,j]],self.cause[[i,j]],self.knots[-1])
            k = int(np.searchsorted(self.knots[1:-1],day,side='right'))
            pairs.append((int(position),int(position)+1,k,first,second))
        return self.get(idx,True),pairs


def mate_category(time,cause,horizon):
    t,d = np.asarray(time),np.asarray(cause)
    if (d<0).any() or not np.any(d>0):
        return 0,-1,-1
    day = int(np.ceil(t[d>0].min()))
    if day>horizon:
        return 0,-1,-1
    c = np.where((d>0)&(np.ceil(t)==day),d,np.where(t>day,0,-1))
    return (day,int(c[0]),int(c[1])) if (c>=0).all() and c[0]!=c[1] else (0,-1,-1)


def _wide_blocks(inputs):
    return [np.column_stack((inputs.arrays[k],inputs.arrays['residual_'+k])) for k in BLOCKS]


def _fit_daily_wide(x,time,cause,knots,causes,init,penalty,*,time_basis_rank=1):
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    n,b = len(time),len(knots)-1
    d = np.ceil(np.minimum(time,knots[-1]+1)).astype(int)
    exposure = day_exposure(knots,d)
    event = (cause>0)&(d<=knots[-1])
    k = np.searchsorted(knots[1:-1],d[event],side='right')
    y = np.zeros((n,b,causes))
    y[np.flatnonzero(event),k,cause[event]-1] = 1.
    count = exposure+y.sum(-1)
    # Empirical per-bin cause log-odds reference prevents rare-event intercept distortion in values_only!
    emp_events = y.sum(0) + .5
    emp_days = np.maximum(count.sum(0)[:, None], 1.)
    prior_bias = np.clip(np.log(emp_events / np.maximum(emp_days - emp_events.sum(-1, keepdims=True), 1.)), -14., -1.)
    ev_rate = max(.02, float(event.mean()))
    coef_pen = penalty * ev_rate
    bias_pen = 1e-4

    x = np.asarray(x,float)
    width = x.shape[1]
    m = max(1, min(b, int(time_basis_rank)))
    if m == 1:
        pen_vec = np.r_[np.full(width*causes, coef_pen), np.full(b*causes, bias_pen)]
        ref = np.r_[np.zeros(width*causes), prior_bias.ravel()]

        def objective(w):
            coef,bias = w.reshape(-1,causes)[:width],w.reshape(-1,causes)[width:]
            logits = (x@coef)[:,None]+bias
            logz = np.logaddexp(0.,logsumexp(logits,axis=-1))
            residual = count[...,None]*np.exp(logits-logz[...,None])-y
            grad = np.concatenate((x.T@residual.sum(1),residual.sum(0)),axis=0).ravel()/n
            diff = w-ref
            return ((np.sum(count*logz)-np.sum(y*logits))/n+.5*np.dot(pen_vec*diff,diff),
                    grad+pen_vec*diff)

        fit = minimize(objective,ref,jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-9,'gtol':1e-5})
        if not fit.success:
            raise ArithmeticError(f'proper-fold wide initialization did not converge: {fit.message}')
        return fit.x.reshape(-1,causes)[:width],fit.x.reshape(-1,causes)[width:]

    b_mat = _time_basis_matrix(b, m, dtype=torch.float64).numpy()
    slope_factors = np.r_[1., np.full(m - 1, 2.5)]
    pen_coef = np.broadcast_to((coef_pen * slope_factors)[None, :, None], (width, m, causes)).ravel()
    pen_vec = np.r_[pen_coef, np.full(b*causes, bias_pen)]
    ref = np.r_[np.zeros(width*m*causes), prior_bias.ravel()]

    def objective_np(w):
        wc = w[:width*m*causes].reshape(width, m, causes)
        bias = w[width*m*causes:].reshape(b, causes)
        c_bin = np.einsum('wmc,bm->wbc', wc, b_mat)
        logits = np.einsum('nw,wbc->nbc', x, c_bin) + bias
        logz = np.logaddexp(0., logsumexp(logits, axis=-1))
        residual = count[..., None] * np.exp(logits - logz[..., None]) - y
        g_cbin = np.einsum('nw,nbc->wbc', x, residual) / n
        g_wc = np.einsum('wbc,bm->wmc', g_cbin, b_mat).ravel()
        g_bias = residual.sum(0).ravel() / n
        grad = np.r_[g_wc, g_bias]
        diff = w - ref
        return ((np.sum(count*logz) - np.sum(y*logits))/n + .5*np.dot(pen_vec*diff, diff),
                grad + pen_vec*diff)

    fit = minimize(objective_np, ref, jac=True, method='L-BFGS-B', options={'maxiter':500, 'ftol':1e-9, 'gtol':1e-5})
    if not fit.success:
        raise ArithmeticError(f'proper-fold non-proportional wide initialization did not converge: {fit.message}')
    return fit.x[:width*m*causes].reshape(width, m, causes), fit.x[width*m*causes:].reshape(b, causes)


def _fit_spline_wide(x, time, cause, knots, basis, donor_width, causes, init, penalty):
    from scipy.optimize import minimize

    d = np.ceil(np.minimum(time,knots[-1]+1)).astype(int)
    exposure = day_exposure(knots,d)
    event = (cause>0)&(d<=knots[-1])
    day = np.searchsorted(knots[1:-1],d,side='right')
    b, m = basis.shape
    n, width = x.shape
    y = np.zeros((n,b,causes))
    y[np.flatnonzero(event),day[event],cause[event]-1] = 1.
    dx, rx = x[:,:donor_width].astype(float), x[:,donor_width:].astype(float)
    start = np.zeros(donor_width+(width-donor_width+1)*m*causes)
    start[-m*causes:] = init
    reg = np.full_like(start, penalty*max(.02,float(event.mean())))
    reg[-m*causes:] = 1e-4

    def objective(w):
        donor = w[:donor_width]
        coef = w[donor_width:].reshape(-1,m,causes)
        c_bin = np.einsum('wmc,bm->wbc', coef, basis)
        out = 0.
        der_d = np.zeros_like(donor)
        der_r = np.zeros_like(c_bin)
        for j in range(0,n,4096):
            i = slice(j,min(j+4096,n))
            eta = (dx[i]@donor)[:,None,None]+np.einsum('nw,wbc->nbc',rx[i],c_bin[:-1])+c_bin[-1]
            rates = np.exp(eta)
            total = rates.sum(-1)
            ratio = -np.expm1(-total)
            log_fraction = np.log(ratio/total)
            out += (exposure[i]*total - (y[i]*eta).sum(-1) - y[i].sum(-1)*log_fraction).sum()
            tail = np.where(total < 1e-4, .5-total/12., 1./total - np.exp(-total)/ratio)
            grad = (exposure[i]+y[i].sum(-1)*tail)[...,None]*rates-y[i]
            der_d += dx[i].T@grad.sum((1,2))
            der_r[:-1] += np.einsum('nw,nbc->wbc',rx[i],grad)
            der_r[-1] += grad.sum(0)
        offset = w-start
        dcoef = np.einsum('wbc,bm->wmc',der_r,basis)
        score = out/n+.5*np.dot(reg*offset,offset)
        return score, np.r_[der_d,dcoef.ravel()]/n+reg*offset

    fit = minimize(objective,start,jac=True,method='L-BFGS-B',bounds=[(-25.,25.)]*len(start),
                   options={'maxiter':500,'ftol':1e-9,'gtol':1e-5})
    if not fit.success:
        raise ArithmeticError('proper-fold spline wide initialization did not converge')
    coef = fit.x[donor_width:].reshape(-1,m,causes)
    return fit.x[:donor_width,None],coef[:-1],coef[-1]


def _fit_pinball_wide(x, y_log, tau, l2=2e-2):
    """Fast smooth-Huber pinball regression on proper-fold observed log1p(SCr)."""
    from scipy.optimize import minimize

    n, d = x.shape
    q0 = float(np.quantile(y_log, tau))
    eps = .015
    pen = np.r_[np.full(d, l2), 0.]
    start = np.r_[np.zeros(d), q0]

    def obj(w):
        pred = x @ w[:-1] + w[-1]
        r = y_log - pred
        # Smooth Huber pinball: derivative wrt r is tau for r >> eps, (tau-1) for r << -eps
        abs_s = np.hypot(r, eps)
        loss = .5 * ((2.*tau - 1.) * r + abs_s - eps).mean() + .5 * float(np.dot(pen * w, w))
        g_r = .5 * ((2.*tau - 1.) + r / abs_s) / n
        grad = np.r_[-(x.T @ g_r) + pen[:-1] * w[:-1], -g_r.sum() + pen[-1] * w[-1]]
        return loss, grad

    res = minimize(obj, start, jac=True, method='L-BFGS-B', options={'maxiter': 250, 'ftol': 1e-9, 'gtol': 1e-6})
    return res.x[:-1], float(res.x[-1])


def _add_ple(net, block, knots):
    from .network import AdditivePLE

    out = 1 if block == 0 and net.spline_knots is not None else net.time_basis_rank*net.n_causes
    net.ple.append(AdditivePLE(knots, out))
    if net.log_quantiles:
        net.ple_lab.append(AdditivePLE(knots.clone(), 6))


@torch.no_grad()
def initialize_wide(net,inputs,proper,opt):
    from sklearn.linear_model import LogisticRegression

    arrays = _wide_blocks(inputs)
    widths = np.cumsum([x.shape[1] for x in arrays])[:-1]
    flat = np.column_stack(arrays)
    bins = len(inputs.knots)-1
    tb_rank = net.time_basis_rank
    if opt['architecture'].get('ple'):
        for block, x in enumerate(arrays):
            q = np.zeros((len(FAMILIES),x.shape[1],len(opt['ple_quantiles'])),'f4')
            for name in inputs.studies:
                j = FAMILIES.index(name)
                rows = inputs.offset[name]+proper[name]
                q[j] = np.quantile(x[rows],opt['ple_quantiles'],axis=0).T
            _add_ple(net, block, net.time_bias.weight.new_tensor(q))
    for name in inputs.studies:
        j = FAMILIES.index(name)
        rows = inputs.offset[name]+proper[name]
        causes = CAUSES[j]
        trained = rows[inputs.cause[rows]>=0]
        if causes and len(trained):
            if net.spline_knots is not None:
                donor, coef, bias = _fit_spline_wide(flat[trained],inputs.time[trained],inputs.cause[trained],
                    inputs.knots,net.time_basis.cpu().numpy(),widths[0],causes,opt['init_log_odds'],opt['wide_l2'])
                net.wide_coeff[0][j] = net.wide_coeff[0].new_tensor(donor)
                for layer,c in zip(net.wide_coeff[1:],np.split(coef,[widths[1]-widths[0]],axis=0)):
                    layer[j,:,:,:causes] = layer.new_tensor(c)
            else:
                coef,bias = _fit_daily_wide(flat[trained],inputs.time[trained],inputs.cause[trained],inputs.knots,
                                           causes,opt['init_log_odds'],opt['wide_l2'],time_basis_rank=tb_rank)
                for layer,c in zip(net.wide_coeff,np.split(coef,widths,axis=0)):
                    if tb_rank == 1:
                        layer[j,:,:causes] = layer.new_tensor(c)
                    else:
                        layer[j,:,:,:causes] = layer.new_tensor(c)
            net.time_bias.weight[j].reshape(net.head_bins,net.n_causes)[:,:causes] = net.time_bias.weight.new_tensor(bias)
        for k,y in enumerate(inputs.arrays['binary'].T):
            use = rows[y[rows]>=0]
            if len(np.unique(y[use]))<2:
                net.wide_binary_bias.weight[j,k] = 0.
                continue
            model = LogisticRegression(C=.3,max_iter=400).fit(flat[use],y[use])
            net.wide_binary_bias.weight[j,k] = float(model.intercept_[0])
            for layer,c in zip(net.wide_binary,np.split(model.coef_[0],widths)):
                layer[j,:,k] = layer.new_tensor(c)
        if net.log_quantiles:
            for k, y_col in enumerate(inputs.arrays['labs'].T):
                obs = rows[np.isfinite(y_col[rows])]
                if len(obs) < 20:
                    continue
                y_log = np.log1p(np.maximum(y_col[obs], 0.))
                x_obs = flat[obs]
                w_lo, b_lo = _fit_pinball_wide(x_obs, y_log, .05, l2=3e-2)
                w_md, b_md = _fit_pinball_wide(x_obs, y_log, .50, l2=2e-2)
                w_hi, b_hi = _fit_pinball_wide(x_obs, y_log, .95, l2=3e-2)
                # Parameterization for wide=True: mid = raw_0, low = mid - softplus(raw_2), high = mid + softplus(raw_4)
                # At x_obs mean (~0), softplus(raw_2_bias) = max(0.02, b_md - b_lo), linear approx around b_d = b_md - b_lo:
                d_lo = max(.03, b_md - b_lo)
                d_hi = max(.03, b_hi - b_md)
                inv_sp = lambda u: float(np.log(np.expm1(min(u, 20.))))
                sig_lo = float(1. - np.exp(-d_lo))
                sig_hi = float(1. - np.exp(-d_hi))
                raw2_w = (w_md - w_lo) / max(sig_lo, .15)
                raw4_w = (w_hi - w_md) / max(sig_hi, .15)
                net.lab_task.weight[j, k] = b_md
                net.lab_task.weight[j, 2 + k] = inv_sp(d_lo)
                net.lab_task.weight[j, 4 + k] = inv_sp(d_hi)
                for layer, c_md, c_lo, c_hi in zip(net.wide_lab, np.split(w_md, widths),
                                                   np.split(raw2_w, widths), np.split(raw4_w, widths)):
                    layer[j, :, k] = layer.new_tensor(c_md)
                    layer[j, :, 2 + k] = layer.new_tensor(c_lo)
                    layer[j, :, 4 + k] = layer.new_tensor(c_hi)


def joint_model_spec(inputs, cfg, device):
    opt = cfg['torch']
    return {'widths': tuple(inputs.arrays[k].shape[1] for k in BLOCKS),
            'hidden': opt['hidden_a100'] if torch.device(device).type == 'cuda' else opt['hidden'],
            'bins': len(inputs.knots)-1, 'lab_sigma_floor': cfg['registry']['lab_sigma_floor'],
            'architecture': opt['architecture'], 'family_widths': tuple(inputs.family_widths)}


def _joint_model(spec, device):
    return OrganNet(spec['widths'], 2*HISTORY_WIDTH, len(FAMILIES), spec['hidden'], spec['bins'], CAUSES,
                    spec['lab_sigma_floor'], architecture=spec['architecture'], family_widths=spec['family_widths']).to(device)


def load_scoring_model(path, spec, device, provenance, epochs):
    """Load a final checkpoint without constructing or restoring an optimizer."""
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    # The training checkpoint carries optimizer and RNG state too; keep them off the device.
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload['provenance'] != provenance or payload['epoch'] != epochs:
        raise ValueError('fold scoring requires the matching final checkpoint')
    # Reconstructing the module should not consume the caller's RNG stream.
    with torch.random.fork_rng(devices=[]):
        model = _joint_model(spec, device)
    state = payload['model']
    # PLE modules are appended at initialization once proper quantile knots exist.
    # Their registered buffers carry those exact knots; never fit them in scoring.
    if model.wide and spec['architecture'].get('ple'):
        for i in range(len(BLOCKS)):
            _add_ple(model, i, state[f'ple.{i}.knots'].to(device))
    model.load_state_dict(state)
    return model


def prepare_scoring_input(inputs, name, rows, chunk, *, guard=None):
    """Snapshot just the transformed cal/test inputs. History is ragged, not globally padded."""
    indices = inputs.offset[name] + rows
    arrays = {k: inputs.arrays[k][indices] for k in (*BLOCKS, *RESIDUALS, 'task')}
    counts, values, days = [], [], []
    for start in range(0, len(rows), chunk):
        if guard is not None:
            guard()
        part = inputs.get(indices[start:start+chunk], False)
        present = part['present'].numpy()
        counts.append(present.sum(1))
        values.append(part['history'].numpy()[present])
        days.append(part['days'].numpy()[present])
    return {'arrays': arrays, 'offsets': np.r_[0, np.cumsum(np.concatenate(counts))],
            'history': np.concatenate(values), 'days': np.concatenate(days)}


class PreparedScoringInput:
    """Inference-only input adapter for predict; its row IDs are positions in [cal | test]."""

    def __init__(self, name, prepared, knots):
        self.offset = {name: 0}
        self.knots = knots
        self.prepared = prepared

    def get(self, idx, train):
        if train:
            raise ValueError('prepared score inputs do not contain training labels')
        data = self.prepared
        start = data['offsets'][idx]
        counts = data['offsets'][idx+1] - start
        wide = counts.max(initial=0)
        present = np.arange(wide) < counts[:, None]
        row, col = np.where(present)
        take = start[row] + col
        history = np.zeros((len(idx), wide, 2*HISTORY_WIDTH), 'f4')
        # Proper-fitted Scale.transform encodes padding as zero values and one missingness bit per channel.
        history[..., HISTORY_WIDTH:] = 1.
        days = np.zeros((len(idx), wide), 'f4')
        history[present], days[present] = data['history'][take], data['days'][take]
        batch = {k: a[idx] for k, a in data['arrays'].items()}
        batch.update(history=history, days=days, present=present)
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in batch.items()}


def fit_joint(studies,proper,cfg,device,bf16,seed,epochs,path,provenance,history,*,pretrained=None,guard=None):
    if guard is not None:
        guard(force=True)
    torch.manual_seed(seed)
    if torch.get_num_threads()!=1:
        torch.set_num_threads(1)
    inputs = JointInput(studies,proper,cfg,history)
    if guard is not None:
        guard(force=True)
    opt = cfg['torch']
    net = _joint_model(joint_model_spec(inputs, cfg, device), device)
    with torch.no_grad():
        net.time_bias.weight.fill_(opt['init_log_odds'])
    if net.wide:
        initialize_wide(net,inputs,proper,opt)
    if net.log_quantiles and not net.wide:
        with torch.no_grad():
            for name in inputs.studies:
                j = FAMILIES.index(name)
                rows = inputs.offset[name]+proper[name]
                for k,y in enumerate(inputs.arrays['labs'][rows].T):
                    y = y[np.isfinite(y)]
                    if not len(y):
                        continue
                    lo,mid,hi = np.quantile(np.log1p(y),[.05,.5,.95])
                    f = np.clip(lo/max(mid,.01),.01,.99)
                    init = [np.log(np.expm1(max(mid,.01))),np.log(f/(1-f)),np.log(np.expm1(max(.025,hi-mid)))]
                    net.lab_task.weight[j,k::2] = net.lab_task.weight.new_tensor(init)
    if pretrained is not None:
        with torch.no_grad():
            for k,v in net.state_dict().items():
                if k.startswith(('static.','gates.','history.','query.','key.','value.')) and k in pretrained and v.shape==pretrained[k].shape:
                    v.copy_(pretrained[k])
    params = list(net.parameters())
    if net.wide and net.rezero:
        gate = net.interaction_gate
        params = [{'params':[p for p in params if p is not gate]},
                  {'params':[gate],'lr':opt['gate_lr'],'weight_decay':0.}]
    betas = tuple(opt.get('betas', (.9, .95)))
    optim = torch.optim.AdamW(params,lr=opt['lr'],betas=betas,weight_decay=opt['weight_decay'],foreach=False)
    units = inputs.units(proper)
    size = opt['cpu_batch'] if torch.device(device).type=='cpu' and opt.get('logical_steps') else opt['batch']
    count = (len(units)+size-1)//size
    target = opt.get('logical_steps') or count*epochs
    epochs = (target+count-1)//count
    scheduler = None
    if opt.get('warmup_cosine'):
        from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

        warm = min(opt['warmup_steps'],max(0,target-1))
        decay = CosineAnnealingLR(optim,max(1,target-warm))
        scheduler = (SequentialLR(optim,[LinearLR(optim,start_factor=.2,total_iters=warm),decay],[warm]) if warm else decay)
    temp = opt.get('task_sampling')
    prios = opt.get('task_priorities')
    step_tasks = inputs.arrays['task'][units[:,0]]
    primary = cfg['registry'].get('ablation_arm') == ARMS[0]
    inactive = np.array([i for i,n in enumerate(FAMILIES) if n not in arm_families(ARMS[0])])
    if primary and (np.isin(step_tasks,inactive).any() or not prios or any(prios[FAMILIES[i]] != 0. for i in inactive)):
        raise ValueError('primary fit admitted a non-renal optimization unit')
    sampled = None
    if temp is not None or prios is not None:
        counts = np.bincount(step_tasks)[step_tasks].astype(float)
        sampled = counts**((temp if temp is not None else 1.) - 1.)
        if prios:
            p_vec = np.array([float(prios.get(f, 1.)) for f in FAMILIES])[step_tasks]
            sampled = sampled * p_vec
        sampled /= sampled.sum()
    micro, first, retries = opt['microbatch'],0,0
    if path is not None and path.exists():
        first,micro = load_checkpoint(path,net,optim,provenance,scheduler=scheduler)
        if not 0<=first<=epochs:
            raise ValueError('checkpoint epoch outside registered schedule')
    steps = min(target,first*count)
    draws = np.zeros(len(FAMILIES),int)
    net.train()
    for epoch in range(first,epochs):
        rng = np.random.default_rng([seed,epoch])
        order = rng.permutation(len(units)) if sampled is None else rng.choice(len(units),len(units),p=sampled)
        for start in range(0,len(order),size):
            if steps>=target:
                break
            if guard is not None:
                guard()
            ids = order[start:start+size]
            batch,pairs = inputs.pack(units[ids])
            micro, total = update(net,optim,batch,pairs,opt,micro,bf16,None)
            retries += total
            steps += 1
            draws += np.bincount(step_tasks[ids],minlength=len(FAMILIES))
            if scheduler is not None:
                scheduler.step()
        if path is not None:
            checkpoint(path,net,optim,provenance,epoch+1,micro,scheduler=scheduler)
    if guard is not None:
        guard(force=True)
    if primary:
        if draws[inactive].any():
            raise AssertionError('non-renal draw in the primary fit')
        for name,param in net.named_parameters():
            if (param.grad is not None and param.grad.ndim and param.shape[0]==len(FAMILIES) and
                    (name.startswith(('adapter_', 'time_bias.', 'wide_', 'lab_task.', 'ple.', 'ple_lab.', 'uncertainty.'))
                     or name=='interaction_gate') and torch.any(param.grad[inactive.tolist()])):
                raise AssertionError('non-renal task gradient in the primary fit')
    return net,inputs,{'epochs':epochs,'resumed_epoch':first,'microbatch_final':micro,'oom_retries_this_run':retries,
                       'successful_steps':steps,'task_unit_draws_this_run':dict(zip(FAMILIES,draws.tolist()))}


@torch.no_grad()
def predict_chunks(model, inputs, name, rows, chunk, bf16, *, rate_offset=None):
    """Bounded generator of per-chunk prediction dicts; ``predict`` concatenates this stream.

    ``rate_offset`` is the registered screening offset of shape [B, M, bin, cause] (or a
    broadcastable [B, bin, cause] / singleton-member form). Callers that only need a bounded
    memory lifetime consume chunk by chunk instead of accumulating the full family block.
    """
    model.eval()
    device = next(model.parameters()).device
    offset = None if rate_offset is None else torch.as_tensor(rate_offset)
    if offset is not None and (offset.ndim not in (3, 4) or offset.shape[0] != len(rows)):
        raise ValueError('rate_offset needs one row per requested prediction')
    for a in range(0, len(rows), chunk):
        i = inputs.offset[name]+rows[a:a+chunk]
        batch = {k: v.to(device) for k, v in inputs.get(i, False).items()}
        piece = None if offset is None else offset[a:a+chunk].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            out = model(batch, rate_offset=piece) if piece is not None else model(batch)
        active = CAUSES[FAMILIES.index(name)]

        def cpu(v):
            return v.float().cpu().numpy()
        part = {'eta': cpu(out['logits'][:, :, 1:1+active]), 'relative': cpu(out['relative'][:, :, :1+active]),
                'mean': cpu(out['mean']), 'sigma': cpu(out['sigma']), 'binary': cpu(out['binary'].sigmoid()),
                'binary_blocks': cpu(out['binary_blocks']), 'lab_blocks': cpu(out['lab_blocks']),
                'blocks': cpu(torch.stack(out['blocks'], dim=1)[:, :, :, :active]),
                'wide_log_quantiles': np.full(len(out['mean']), bool(model.wide and model.log_quantiles))}
        if 'member_logits' in out:
            part['member_eta'] = cpu(out['member_logits'][..., 1:1+active])
            d, _, _, b = out['blocks']
            c, r = out['member_compat'], out['member_recipient']
            part['member_blocks'] = cpu(torch.stack((d[:, None].expand_as(c), r, c,
                                                    b[:, None].expand_as(c)), dim=1)[..., :active])
        if 'log_rates' in out and active:
            part['spline_rates'] = np.ones(len(part['eta']), bool)
        if 'quantiles' in out:
            part['quantiles'] = cpu(out['quantiles'])
        yield part


@torch.no_grad()
def predict(model,inputs,name,rows,chunk,bf16,*,rate_offset=None):
    all_parts = list(predict_chunks(model, inputs, name, rows, chunk, bf16, rate_offset=rate_offset))
    if not all_parts:
        b, a = len(inputs.knots)-1, CAUSES[FAMILIES.index(name)]
        return {'eta':np.empty((0,b,a)), 'relative':np.empty((0,b,1+a)), 'mean':np.empty((0,2)),
                'sigma':np.empty((0,2)), 'binary':np.empty((0,2)), 'blocks':np.empty((0,4,b,a)),
                'binary_blocks':np.empty((0,4,2)), 'lab_blocks':np.empty((0,4,2)),
                'wide_log_quantiles':np.empty(0,bool)}
    return {k:np.concatenate([a[k] for a in all_parts]) for k in all_parts[0]}


def training_identity(source,config,fold,seed,extra):
    return sha256(json.dumps([source,config,fold,seed,extra],sort_keys=True).encode()).hexdigest()


def preflight(kind,bf16,cfg):
    from .registry import _trial_config, renal_config

    device = torch.device(kind)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = {'device':kind, 'torch_runtime':str(torch.__version__), 'bf16_verified':False, 'cuda_allocator_oom_verified':False}
    if kind=='cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; no registry accelerator model ran')
        device = torch.device('cuda',torch.cuda.current_device())
        p = torch.cuda.get_device_properties(device)
        if 'A100' not in p.name or p.total_memory < 75*(1<<30) or not bf16 or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError('an A100 80 GB with native BF16 is required')
        ones = torch.ones((16,16),device=device,dtype=torch.float64)
        if not torch.equal(ones@ones,ones*16):
            raise AssertionError('native FP64 primitive failed')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            product = ones.float()@ones.float()
        if product.dtype!=torch.bfloat16 or not torch.all(product==16):
            raise AssertionError('native BF16 primitive failed')
        out.update(gpu=p.name,vram_bytes=p.total_memory,cuda_runtime=torch.version.cuda)
    torch.manual_seed(198)
    x = torch.randn((5,3),device=device,dtype=torch.float64,requires_grad=True)
    y = torch.randn((5,2),device=device,dtype=torch.float64)
    value = sum(dependence(x,y,1.,1.,2))
    derivative = torch.autograd.grad(value,x)[0][0,0]
    offset = torch.zeros_like(x)
    offset[0,0] = 1.e-5
    with torch.no_grad():
        finite = (sum(dependence(x+offset,y,1.,1.,3))-sum(dependence(x-offset,y,1.,1.,4)))/2.e-5
    out['blockwise_fd_abs_error'] = float(abs(derivative-finite))
    if out['blockwise_fd_abs_error'] > 1e-8:
        raise AssertionError('dependence gradient threshold failed')
    registered = renal_config(cfg, ARMS[0], kind)
    mode = _trial_config(registered, 'sota_tabm')['torch']
    knots = np.asarray(registered['registry']['daily_knots'])
    horizons = np.asarray(registered['registry']['horizons'])
    n, bins = 6, len(knots) - 1
    rng = torch.Generator().manual_seed(12)
    batch = {k:torch.cat((torch.randn(n,2,generator=rng),torch.zeros(n,2)),dim=1) for k in (*BLOCKS,*RESIDUALS)}
    batch['donor'][1] = batch['donor'][0]
    batch['residual_donor'][1] = batch['residual_donor'][0]
    batch['recipient'][-1,[1,3]] = torch.tensor([0.,1.])
    task = torch.tensor([0, 0, 1, 1, FAMILIES.index('recovery'), 0])
    day = np.array([0, 0, 14, 28, 0, 3])
    horizons_exp = torch.from_numpy(day_exposure(knots, horizons + 1)).float().expand(n, -1, -1)
    batch.update(history=torch.cat((torch.randn(n, 2, 2, generator=rng), torch.zeros(n, 2, 2)), dim=-1),
                 days=torch.tensor([[-16., -1.]]*n), present=torch.ones(n, 2, dtype=torch.bool),
                 task=task, known=torch.tensor([True, True, True, True, False, True]),
                 exposure=torch.from_numpy(day_exposure(knots, day)).float(),
                 event_bin=torch.from_numpy(np.searchsorted(knots[1:-1], day, side='right')),
                 event=torch.tensor([1, 2, 1, 0, 0, 2]), labs=torch.ones(n, 2),
                 binary=torch.arange(n)[:, None].remainder(2).expand(-1, 2),
                 pair_ipcw=torch.arange(n, dtype=torch.float32), pair_exposure=horizons_exp[:, 0],
                 horizon_target=torch.tensor([[1, 1], [2, 2], [1, 1], [0, 0], [-1, -1], [2, 2]]),
                 horizon_weight=torch.ones(n, len(horizons)), horizon_duration=horizons_exp)
    base = OrganNet((4,4,4),4,len(FAMILIES),8,bins,CAUSES,.1,architecture=mode['architecture'],
                    family_widths=tuple((4,4,4) if i in task.tolist() else (0,0,0) for i in range(len(FAMILIES)))).to(device)
    with torch.no_grad():
        base.time_bias.weight.fill_(mode['init_log_odds'])
        # Exercise gradients through the deep branch, which starts at ReZero in real fits.
        base.interaction_gate.fill_(.15)
        for i in range(len(BLOCKS)):
            grid = torch.linspace(-2., 2., len(mode['ple_quantiles']), device=device).expand(len(FAMILIES), 8, -1).clone()
            _add_ple(base, i, grid)
    fp64 = deepcopy(base).double()
    check = {k:v.to(device=device,dtype=torch.float64 if v.is_floating_point() else v.dtype) for k,v in batch.items()}
    z = check['residual_recipient'].requires_grad_()
    def probe(x):
        v = fp64(dict(check,residual_recipient=x))
        return v['mean'][0,0]+v['relative'][0,0,1]
    step = torch.zeros_like(z)
    step[0,0] = 1e-5
    derivative = torch.autograd.grad(probe(z),z)[0][0,0]
    with torch.no_grad():
        finite = (probe(z+step)-probe(z-step))/2e-5
    out['periodic_gate_fd_abs_error'] = float(abs(derivative-finite))
    if not out['periodic_gate_fd_abs_error']<=1e-8:
        raise AssertionError('periodic gated adapter gradient threshold failed')
    def evaluate(model,amp):
        with torch.no_grad(),torch.autocast(kind,dtype=torch.bfloat16,enabled=amp):
            z = model({k:v.to(device) for k,v in batch.items()})
            logits = z['member_logits']
            active = torch.arange(1, logits.shape[-1], device=device) <= model.active[task.to(device), None]
            causes = logits[..., 1:].masked_fill(~active[:, None, None], 0.)
            return torch.cat((z['mean'].ravel(),z['sigma'].ravel(),z['binary'].ravel(),causes.ravel()))
    flt, alt = evaluate(base,False),evaluate(base,bf16)
    out['bf16_forward_max_abs_error'] = float((flt-alt).abs().max()) if bf16 else None
    if bf16 and (not torch.isfinite(alt).all() or out['bf16_forward_max_abs_error'] > .35):
        raise AssertionError('mixed precision forward tolerance exceeded')
    ref, replay = deepcopy(base),deepcopy(base)
    if not bf16:
        ref.double(); replay.double()
    opt = [torch.optim.AdamW(m.parameters(),lr=.001,foreach=False) for m in (ref,replay)]
    pair = [(0,1,0,1,2)]
    update(ref,opt[0],batch,pair,mode,2,bf16,None)
    probes = (ref.static[0].frequency, ref.residual[1].stems['0'].proj.weight,
              ref.history.query.weight, ref.ple[0].projection, ref.time_bias.weight)
    if not all(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in probes):
        raise AssertionError('sota_tabm preflight did not differentiate all registered branches')
    trigger = False
    def capacity(phase,start,stop):
        nonlocal trigger
        if phase=='backward' and start>0 and not trigger:
            trigger = True
            if kind=='cuda':
                torch.empty((p.total_memory+1,),dtype=torch.uint8,device=device)
                raise AssertionError('preflight allocation exceeded advertised GPU memory without OOM')
            return True
        return False
    micro,nretry = update(replay,opt[1],batch,pair,mode,4,bf16,capacity)
    error = max(float((a.detach()-b.detach()).abs().max()) for a,b in zip(ref.parameters(),replay.parameters()))
    if nretry!=1 or micro!=2 or error > (1e-6 if bf16 else 1e-12):
        raise AssertionError('same-batch optimizer replay differed')
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/'synthetic.pt'
        checkpoint(path,replay,opt[1],'synthetic',1,micro)
        restarted = deepcopy(base)
        if not bf16:
            restarted.double()
        state = torch.optim.AdamW(restarted.parameters(),lr=.001,foreach=False)
        if load_checkpoint(path,restarted,state,'synthetic')!=(1,2):
            raise AssertionError('incorrect restart epoch or microbatch size')
        update(replay,opt[1],batch,pair,mode,2,bf16,None)
        update(restarted,state,batch,pair,mode,2,bf16,None)
        if not all(torch.equal(a,b) for a,b in zip(replay.parameters(),restarted.parameters())):
            raise AssertionError('checkpoint continuation is not exact')
    out.update(same_batch_retry_max_abs_error=error,checkpoint_replay=True,sota_tabm_step_verified=True,
               bf16_verified=bf16,cuda_allocator_oom_verified=kind=='cuda')
    return out
